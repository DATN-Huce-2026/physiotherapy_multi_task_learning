# Hướng Dẫn Cập Nhật Logic Tích Hợp Model v15 Vào Backend & Frontend (App / Web)

Tài liệu này tổng hợp đầy đủ các thay đổi kỹ thuật khi nâng cấp từ các phiên bản cũ (`Model v11` / `Model v12`) lên **`Model v15` (Staged Exercise-Conditioned MTL + Suy luận lỗi sinh cơ học)**, giúp đồng bộ chính xác giữa **AI Service**, **Backend API / Database**, **App Bệnh nhân** và **Web Quản trị Bác sĩ**.

> **Tài liệu liên quan:**
> - Đặc tả Input / Output JSON chuẩn: [model_io_specification.md](model_io_specification.md)
> - Nghiệp vụ tổng thể hệ thống: [nghiep_vu_he_thong.md](nghiep_vu_he_thong.md)
> - Danh mục 8 bài tập & mã lỗi `Error1`–`Error3`: [danh_sach_bai_tap.md](danh_sach_bai_tap.md)

---

## 1. Bảng Tóm Tắt Phạm Vi Cần Cập Nhật

| Phân hệ | Mức độ thay đổi | Nội dung cần cập nhật chính |
| :--- | :---: | :--- |
| **1. AI Service (Python)** | **Bắt buộc cập nhật** | Đồng bộ thư mục `src/rehab_mtl/` mới nhất + `Model v15/best_model.pt`; truyền `expected_exercise` vào cả `predict()` và `assess()`; dùng `AutoAttemptDetector` (`video_mode="auto"`) khi xử lý video upload. |
| **2. Backend API & DB** | **Cập nhật nhẹ** | Lấy `exercise_code` từ phác đồ bác sĩ giao gửi sang AI Service làm `expected_exercise`; phân biệt `WrongExercise` với lỗi kỹ thuật `Error1/2/3` khi cộng dồn số rep và thống kê lỗi. |
| **3. App Bệnh nhân (FE)** | **Cập nhật nhẹ** | Đảm bảo **không lật gương ảnh gốc** trước khi chạy MediaPipe (tránh đảo trái/phải `SFL`/`SFR`, `SAL`/`SAR`); hiển thị phản hồi theo 4 trạng thái kết quả (`skipped`, `ĐÚNG`, `WrongExercise`, `Error1/2/3`). |
| **4. Web Bác sĩ (FE)** | **Giữ nguyên / Tinh chỉnh nhỏ** | JSON kết quả giữ nguyên tương thích ngược; chỉ cần tách riêng `"WrongExercise"` khỏi biểu đồ thống kê lỗi kỹ thuật (`Error1`–`Error3`). |

---

## 2. Cập Nhật Tại AI Assessment Service (Backend Python)

### 2.1. Các file bắt buộc đồng bộ từ repo Model sang AI Service

Nếu AI Service nằm ở project riêng (ví dụ FastAPI / Flask microservice), cần copy đè các file mới nhất sau:

1. **Trọng số mô hình:**
   - `artifacts/Model v15/best_model.pt`
2. **Mã nguồn package `src/rehab_mtl/`:**
   - `src/rehab_mtl/models/shared_backbone.py` *(bổ sung nhánh `error_temporal_backbone` và `exercise_embedding`)*
   - `src/rehab_mtl/inference/predictor.py` *(tự động nhận diện thế hệ model và nhận `expected_exercise`)*
   - `src/rehab_mtl/inference/assessment.py` *(bảng ánh xạ lỗi sinh cơ học `CROSS_EXERCISE_BIOMECHANICAL_MAP`)*
   - `src/rehab_mtl/inference/error_descriptions.json` *(mô tả tiếng Việt cho 8 bài tập)*
   - `src/rehab_mtl/inference/mediapipe_to_kinect.py`, `recorder.py`, `attempt_detector.py`
   - `src/rehab_mtl/features/angles.py` & `src/rehab_mtl/datasets/label_maps.py`

---

### 2.2. Load Model 1 lần duy nhất khi khởi động Server (Singleton)

Không gọi `load_model()` lại ở mỗi request để tránh nghẽn I/O và RAM:

```python
from pathlib import Path
from rehab_mtl.inference.predictor import load_model
from rehab_mtl.inference.assessment import load_descriptions

MODEL_PATH = Path("artifacts/Model v15/best_model.pt")

# Khởi tạo 1 lần khi start FastAPI / Flask lifespan
MODEL = load_model(MODEL_PATH)
DESCRIPTIONS = load_descriptions()
```

---

### 2.3. Thay đổi quan trọng nhất: Truyền `expected_exercise` vào `predict()` và `assess()`

Ở các bản cũ, `predict()` không biết bệnh nhân đang được giao bài nào. Từ **`Model v15` + Cách 1**, khi chấm bài theo phác đồ, Backend **phải truyền mã bài tập được giao (`expected_exercise`) vào cả 2 hàm**:

```python
import numpy as np
from rehab_mtl.features.angles import transform_kinect_sequence_to_angles
from rehab_mtl.inference.predictor import predict
from rehab_mtl.inference.assessment import assess


def score_single_rep_kinect_xyz(
    kinect_xyz: np.ndarray,
    expected_exercise: str | None,
) -> dict:
    """Chấm điểm 1 lần tập từ chuỗi khớp Kinect [T, 25, 3].

    expected_exercise: Mã bài bác sĩ giao ('CTK', 'ELK', 'RTK', 'SFL', 'SFR', 'SAL', 'SAR', 'SFE')
                       hoặc None nếu chạy chế độ tập tự do không chọn bài trước.
    """
    # 1. Đưa gốc tọa độ về khớp SpineBase của frame đầu tiên (giống lúc train)
    xyz = kinect_xyz - kinect_xyz[0, 0].copy()

    # 2. Trích xuất góc giải phẫu 3D và chuẩn hóa độ dài về [90, input_dim]
    features = transform_kinect_sequence_to_angles(xyz, target_length=90)[:, : MODEL.input_dim]
    if features.shape != (90, MODEL.input_dim) or not np.isfinite(features).all():
        raise ValueError("Chuỗi góc đầu vào không hợp lệ")

    # 3. Dự đoán đa tác vụ (truyền expected_exercise cho nhánh bắt lỗi & quality)
    probabilities, quality = predict(
        MODEL,
        features,
        expected_exercise=expected_exercise,
    )

    # 4. Suy luận kết quả Đúng/Sai, điểm số và mã lỗi sinh cơ học
    is_conditioned = bool(
        getattr(MODEL, "exercise_conditioned", False) and expected_exercise is not None
    )
    return assess(
        probabilities,
        quality,
        expected_exercise=expected_exercise,
        exercise_mode="verify",
        conditioned=is_conditioned,
        quality_weight=0.3,
        scoring_mode="penalty",
        descriptions=DESCRIPTIONS,
    )
```

> **Cơ chế bên dưới hoạt động như thế nào khi truyền `expected_exercise`?**
> - Nhánh `heads.exercise` vẫn tự nhận diện độc lập từ chuyển động (bảo toàn 100% độ chính xác của `Model v12`).
> - Nếu bệnh nhân tập bài được giao nhưng sai kỹ thuật làm hình thái động tác biến dạng giống bài liên quan (ví dụ: tập `SAR` nhưng nghiêng lưng bù trừ giống `ELK`, hoặc tập `SFR` nhưng nhấc cả hai tay giống `SFE`), bảng `CROSS_EXERCISE_BIOMECHANICAL_MAP` trong `assessment.py` sẽ tự quy đổi chính xác về lỗi `Error2` / `Error3` của bài đang giao thay vì chấm `ĐÚNG` nhầm hoặc báo lỗi chung chung.
> - Nếu bệnh nhân tập sang hẳn một bài khác nhóm cơ không liên quan (ví dụ giao `ELK` nhưng lại tập `SFE` đan hai tay qua đầu với độ tin cậy `>= 60%`), hệ thống trả về `WrongExercise` (`0.0` điểm).

---

### 2.4. Xử lý Video Upload từ App: Bắt buộc dùng chế độ tự tách rep (`AutoAttemptDetector`)

Khi bệnh nhân tự quay video trên điện thoại rồi upload lên Server, đầu và cuối video luôn có vài giây đứng chờ / bước tới bấm máy, hoặc 1 video quay liền nhiều rep.

- **Không** gom thẳng toàn bộ video thành 1 rep (`clip` mode), vì đoạn đứng nghỉ dài ở đầu/cuối sẽ làm nhiễu nhận diện của các bài tập vai (`SAL`, `SAR`, `SFL`, `SFR`).
- **Nên** chạy luồng `AutoAttemptDetector` + `fallback_recorder` (tham khảo hàm `assess_single_video` trong `scripts/test_all_videos.py` hoặc `run` trong `scripts/assess_exercise.py`):
  1. Tự động phát hiện lúc người tập giữ yên tư thế chuẩn bị -> bắt đầu chuyển động -> trở về tư thế ban đầu để cắt gọn từng rep (`rep 1`, `rep 2`...).
  2. Chỉ dùng `fallback_recorder` (toàn video) làm phương án dự phòng khi cả video không tách được rep nào nhưng vẫn đủ thời lượng `>= 3.0s`.

```mermaid
flowchart LR
    V[Video Upload / Stream] --> MP[MediaPipe Pose<br/>Ảnh gốc KHÔNG lật]
    MP --> K[Kinect 25 khớp 3D]
    K --> AD[AutoAttemptDetector<br/>Tự cắt từng Rep >= 3s]
    AD --> ANG[12 góc x 90 frames]
    ANG --> M15[Model v15 + expected_exercise]
    M15 --> AS[assess + Quy tắc sinh cơ học]
    AS --> JSON[JSON Kết quả từng Rep]
```

---

## 3. Cập Nhật Tại Backend Nghiệp Vụ & Database

### 3.1. Cấu trúc JSON trả về (Tương thích ngược 100%)

Các trường cũ giữ nguyên hoàn toàn; `Model v15` chỉ bổ sung thêm thông tin đối chiếu nhận diện ở cấp root của `assessment`:

```json
{
  "duration_seconds": 6.2,
  "visible_ratio": 1.0,
  "assessment": {
    "exercise_mode": "verify",
    "expected_exercise": "SAR",
    "predicted_exercise": "ELK",
    "predicted_exercise_confidence": 0.477,
    "conditioned": true,
    "exercise": "SAR",
    "exercise_name": "SAR - Dang vai phải sang ngang (Shoulder Abduction Right)",
    "exercise_confidence": 0.335,
    "verdict": "SAI",
    "passed": false,
    "score": 69.9,
    "grade": "Khá",
    "correctness": 33.5,
    "quality": 89.2,
    "warnings": [
      "Hình thái động tác giống ELK - Kéo giãn bên (Étirement latéral) (48%) do lệch kỹ thuật; hệ thống đã chấm lỗi theo bài được giao SAR - Dang vai phải sang ngang (Shoulder Abduction Right)."
    ],
    "error": {
      "reason": "Incorrect",
      "error_type": "Error2",
      "error_type_confidence": 0.477,
      "description": "Thân mình bị nghiêng sang bên bù trừ khi dang tay",
      "body_part": "Spine",
      "body_part_confidence": 0.772,
      "severity": "SmallError",
      "severity_confidence": 0.599,
      "message": "Sai động tác: Thân mình bị nghiêng sang bên bù trừ khi dang tay (48%) - bộ phận: cột sống / thân (77%) - mức độ: nhẹ (60%)"
    }
  }
}
```

*(Nếu người tập làm nhầm hẳn sang bài khác không liên quan, JSON sẽ có thêm `"failure_reason": "exercise_mismatch"` và `"error.error_type": "WrongExercise"`).*

---

### 3.2. Quy tắc cộng dồn kết quả phiên tập (Session Logic) trong Backend

1. **Lấy `expected_exercise` từ Database:** Khi App gọi API chấm điểm cho một mục trong phác đồ (`prescription_item_id`), Backend tự truy vấn `exercise_code` từ Database truyền sang AI Service để đảm bảo an toàn dữ liệu.
2. **Cách đếm số Rep hoàn thành trong 1 Hiệp (Set):**
   - **Trường hợp `skipped` có mặt** *(ví dụ `< 3 giây`, khuất khớp `< 70%`, mất khớp `> 0.5s`)* hoặc **`passed == null`** *(`CHƯA ĐỦ TIN CẬY`)*:
     - **Không tăng** `completed_reps`, không tính vào điểm trung bình buổi tập; trả lý do về App để người bệnh thực hiện lại rep đó.
   - **Trường hợp `passed == false` và `error.error_type == "WrongExercise"`:**
     - Không tính là một rep hoàn thành của bài được giao; cảnh báo người bệnh xem lại hướng dẫn bài tập.
   - **Trường hợp `passed == true` hoặc (`passed == false` với `Error1` / `Error2` / `Error3` / `Other`):**
     - Tăng `completed_reps += 1` (nếu `passed == true` thì tăng thêm `correct_reps += 1`).
     - Cộng `score` vào điểm trung bình phiên tập và lưu bản ghi lỗi (`error_type`, `body_part`, `severity`) vào bảng lịch sử để tổng hợp cho Bác sĩ.

---

## 4. Cập Nhật Tại Frontend (App Bệnh Nhân & Web Bác Sĩ)

### 4.1. Quy tắc Camera cực kỳ quan trọng trên App / Web (Tránh đảo ngược tay Trái / Phải)

Hệ thống có 4 bài tập phân biệt tay trái và tay phải (`SFL` vs `SFR`, `SAL` vs `SAR`).
- **Nếu trích xuất MediaPipe ở phía Client (Web/Mobile JS/Flutter):**
  - Đưa **ảnh gốc chưa lật** từ camera vào `pose.send({ image: rawVideoElement })`.
  - Chỉ lật gương phần hiển thị giao diện cho người dùng dễ nhìn bằng CSS (`transform: scaleX(-1)`).
  - **Tuyệt đối không** lật ngang pixel ảnh trước khi chạy MediaPipe, nếu không tay phải sẽ biến thành tay trái và làm hệ thống báo lỗi nhầm tay (`SFR` biến thành `SFL`).
  - Sử dụng **`poseWorldLandmarks`** (tọa độ 3D tính bằng mét quanh tâm hông), **không** dùng `poseLandmarks` (tọa độ 2D chuẩn hóa `0..1` theo khung hình).

---

### 4.2. Logic hiển thị phản hồi sau mỗi Rep trên App Bệnh nhân

Frontend kiểm tra kết quả trả về theo đúng thứ tự ưu tiên 4 nhánh sau:

| Thứ tự kiểm tra điều kiện JSON | Màu sắc / UI gợi ý | Nội dung hiển thị cho Bệnh nhân |
| :--- | :---: | :--- |
| **1. Có trường `skipped` hoặc `assessment.passed === null`** | Vàng / Xám *(Không tính rep)* | Hiển thị nguyên văn `skipped` hoặc `assessment.warnings[0]` *(VD: "Chỉ thấy đủ khớp ở 55% số frame; hãy đứng lùi lại để thấy toàn thân")*. |
| **2. `assessment.passed === true`** | Xanh lá (`ĐÚNG`) | Hiển thị `score` + `grade` (`Tốt` / `Khá`). Nếu mảng `warnings` có phần tử `"Nhắc nhở nhẹ: ..."`, hiển thị dòng nhắc nhỏ dưới điểm số. |
| **3. `assessment.passed === false` và `error.error_type === "WrongExercise"`** | Cam đậm (`SAI BÀI`) | Hiển thị `error.description` *(VD: "Tập sai bài: cần tập ELK..., nhưng đang tập SFE...")* kèm nút mở nhanh video mẫu của bài được giao. |
| **4. `assessment.passed === false` (Lỗi kỹ thuật `Error1/2/3/Other`)** | Đỏ (`CHƯA ĐẠT`) | - Hiển thị `score` + `grade`.<br>- Dòng chính nổi bật: **`error.description`** *(VD: "Thân mình bị nghiêng sang bên bù trừ khi dang tay")* hoặc đọc giọng nói TTS.<br>- Tô màu vùng cơ thể cần sửa theo **`error.body_part`**:<br>  • `Spine` → Cột sống / Thân người<br>  • `LeftArm` → Cánh tay trái<br>  • `RightArm` → Cánh tay phải<br>  • `BothArms` → Cả hai tay<br>- Badge mức độ theo **`error.severity`**: `SmallError` (*Lỗi nhẹ*) / `LargeError` (*Lỗi nặng*). |

> **Mẹo UX trên App Bệnh nhân:** Khi `assessment.error` đã có mặt (nhánh 4), mảng `assessment.warnings` có thể chứa câu giải thích kỹ thuật (*"Hình thái động tác giống ELK (48%) do lệch kỹ thuật..."*). Trên màn hình Bệnh nhân chỉ cần hiển thị **`error.description`** cho ngắn gọn, dễ hiểu; còn câu trong `warnings` nên lưu log hoặc hiển thị ở màn hình chi tiết của Bác sĩ.

---

### 4.3. Logic hiển thị trên Web Quản trị Bác sĩ (Doctor Portal)

1. **Biểu đồ thống kê lỗi thường gặp theo bài tập:**
   - Khi nhóm dữ liệu (`GROUP BY error_type`) để vẽ biểu đồ lỗi kỹ thuật của từng bài (`Error1`, `Error2`, `Error3`, `Other`), thêm điều kiện lọc **`error_type != 'WrongExercise'`**.
   - Tách số lần `WrongExercise` thành một chỉ số riêng trên thẻ thông tin phiên tập (*"Số lần nhầm động tác"*), giúp bác sĩ biết bệnh nhân đang quên bài hay đang tập đúng bài nhưng yếu cơ / sai tư thế.
2. **Cảnh báo lâm sàng tự động:**
   - Đánh dấu cần chú ý khi bệnh nhân có tỷ lệ `severity == "LargeError"` cao liên tiếp (ví dụ `>= 3` rep lỗi nặng trong 1 buổi) hoặc điểm trung bình phiên giảm mạnh dưới `50.0`.

---

## 5. Checklist Kiểm Tra Nhanh Khi Tích Hợp Xong

- [ ] AI Service đã trỏ đúng vào `artifacts/Model v15/best_model.pt` (`MODEL.exercise_conditioned == True` và `MODEL.use_error_branch == True`).
- [ ] API chấm điểm đã truyền `expected_exercise` vào **cả** `predict()` lẫn `assess(..., conditioned=True)`.
- [ ] Luồng upload file video đã chạy qua `AutoAttemptDetector` (`video_mode="auto"`).
- [ ] Camera trên Web/App chỉ lật gương ở lớp hiển thị CSS, không lật ảnh đầu vào của MediaPipe.
- [ ] Test thử 1 lần tập đúng (`passed: true`, điểm `85–98`), 1 lần tập nghiêng người sai kỹ thuật (`passed: false`, trả đúng `Error1/2/3` + `body_part`), và 1 lần tập khác hẳn bài (`WrongExercise`, `0` điểm) đều hiển thị đúng trên UI.
