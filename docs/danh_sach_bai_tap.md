# Danh Mục Bài Tập Phục Hồi Chức Năng (Exercise Catalog)

Tài liệu này tổng hợp đầy đủ **8 bài tập phục hồi chức năng** hiện được hệ thống Multi-Task Learning hỗ trợ, bao gồm **3 bài tập gốc từ tập dữ liệu KERAAL** và **5 bài tập mới bổ sung từ tập dữ liệu IntelliRehabDS**.

---

## 1. Bảng Tổng Hợp Kí Hiệu & Tên Bài Tập (8 lớp)

| ID (`class_id`) | Kí hiệu (`code`) | Tên bài tập hiển thị (`exercise_name`) | Tên tiếng Việt | Tên gốc (EN / FR) | Nguồn Dataset | Mã gốc trong Dataset | Số mẫu hợp lệ |
| :---: | :---: | :--- | :--- | :--- | :--- | :---: | :---: |
| `1` | **`ELK`** | `ELK - Kéo giãn bên (Étirement latéral)` | Kéo giãn bên / Nghiêng thân mình | Lateral trunk tilt (*Étirement latéral*) | KERAAL | `ELK` | 272 |
| `2` | **`RTK`** | `RTK - Xoay thân (Rotation du tronc)` | Xoay thân mình | Trunk rotation (*Rotation du tronc*) | KERAAL | `RTK` | 281 |
| `3` | **`SFL`** | `SFL - Gập nâng vai trái ra trước (Shoulder Flexion Left)` | Gập / nâng vai trái ra trước | Shoulder Flexion Left | **IntelliRehabDS** *(mới)* | Gesture `3` | 318 |
| `4` | **`SFR`** | `SFR - Gập nâng vai phải ra trước (Shoulder Flexion Right)` | Gập / nâng vai phải ra trước | Shoulder Flexion Right | **IntelliRehabDS** *(mới)* | Gesture `2` | 376 |
| `5` | **`SAL`** | `SAL - Dang vai trái sang ngang (Shoulder Abduction Left)` | Dang vai trái sang ngang | Shoulder Abduction Left | **IntelliRehabDS** *(mới)* | Gesture `5` | 257 |
| `6` | **`SAR`** | `SAR - Dang vai phải sang ngang (Shoulder Abduction Right)` | Dang vai phải sang ngang | Shoulder Abduction Right | **IntelliRehabDS** *(mới)* | Gesture `4` | 277 |
| `7` | **`SFE`** | `SFE - Đan hai tay nâng lên cao (Shoulder Forward Elevation)` | Đan hai tay nâng thẳng lên cao | Shoulder Forward Elevation | **IntelliRehabDS** *(mới)* | Gesture `6` | 260 |

> **Tổng cộng:** 8 bài tập — **841 mẫu** từ KERAAL và **1.488 mẫu** hợp lệ từ IntelliRehabDS (tổng 2.329 mẫu phân loại bài tập).  
> **Lưu ý về KiMoRe:** Tập dữ liệu KiMoRe được dùng bổ trợ cho nhánh chấm điểm chất lượng chuyển động (`quality`), không thêm lớp mới vào danh mục 8 kí hiệu phân loại bài tập (`EXERCISE_TO_ID`).

---

## 2. Chi Tiết Các Bài Tập Gốc (Dataset KERAAL)

| Kí hiệu | Tên bài tập | Mô tả động tác | Nhóm khớp / Bộ phận chính |
| :---: | :--- | :--- | :--- |
| **`CTK`** | Che mặt (*Cache-tête*) | Gập hai tay đưa lên che mặt / chạm đầu, sau đó hạ tay về tư thế ban đầu. | Cả hai tay (`BothArms`) |
| **`ELK`** | Kéo giãn bên (*Étirement latéral*) | Nghiêng thân mình sang một bên kết hợp nâng tay phía trên kéo giãn, tay đối diện giữ dọc thân. | Cột sống / thân (`Spine`), hai tay |
| **`RTK`** | Xoay thân (*Rotation du tronc*) | Nâng hai tay và xoay vặn thân trên sang trái/phải trong khi giữ thân thẳng, không nghiêng sang bên. | Cột sống / thân (`Spine`), cả hai tay (`BothArms`) |

---

## 3. Chi Tiết Các Bài Tập Mới Bổ Sung (Dataset IntelliRehabDS)

Các bài tập mới được trích xuất từ tập **IntelliRehabDS** (chuẩn khung xương Kinect v2 25 khớp), ánh xạ từ mã `GestureLabel` (`2`–`6`) trong tên file gốc sang kí hiệu chuẩn giải phẫu:

| Kí hiệu | Mã gốc IRDS | Tên bài tập | Mô tả động tác | Khớp vận động chính (Kinect v2) |
| :---: | :---: | :--- | :--- | :--- |
| **`SFL`** | Gesture `3` | Gập nâng vai trái ra trước (*Shoulder Flexion Left*) | Giữ thân thẳng, duỗi thẳng cánh tay trái và nâng vai trái về phía trước lên cao rồi hạ xuống; tay phải giữ yên. | `ShoulderLeft`, `ElbowLeft` (`LeftArm`) |
| **`SFR`** | Gesture `2` | Gập nâng vai phải ra trước (*Shoulder Flexion Right*) | Giữ thân thẳng, duỗi thẳng cánh tay phải và nâng vai phải về phía trước lên cao rồi hạ xuống; tay trái giữ yên. | `ShoulderRight`, `ElbowRight` (`RightArm`) |
| **`SAL`** | Gesture `5` | Dang vai trái sang ngang (*Shoulder Abduction Left*) | Giữ thân thẳng, duỗi thẳng cánh tay trái và dang ngang sang bên trái lên cao rồi hạ xuống; tay phải giữ yên. | `ShoulderLeft`, `ElbowLeft` (`LeftArm`) |
| **`SAR`** | Gesture `4` | Dang vai phải sang ngang (*Shoulder Abduction Right*) | Giữ thân thẳng, duỗi thẳng cánh tay phải và dang ngang sang bên phải lên cao rồi hạ xuống; tay trái giữ yên. | `ShoulderRight`, `ElbowRight` (`RightArm`) |
| **`SFE`** | Gesture `6` | Đan hai tay nâng lên cao (*Shoulder Forward Elevation*) | Đan hai tay vào nhau trước thân, giữ thẳng khuỷu tay và nâng đồng thời cả hai tay thẳng lên qua đầu rồi hạ về tư thế ban đầu. | `ShoulderLeft/Right`, `ElbowLeft/Right` (`BothArms`) |

> **Đặc trưng đầu vào bổ sung:** Để phân biệt chính xác giữa động tác nâng tay **ra trước** (`SFL`/`SFR`) và dang tay **sang ngang** (`SAL`/`SAR`), pipeline trích xuất góc khớp đã được mở rộng từ 12 góc lên **14 góc giải phẫu 3D** (bổ sung `left_shoulder_forward` và `right_shoulder_forward`).

---

## 4. Danh Mục Lỗi (`Error1`, `Error2`, `Error3`) Theo Từng Bài Tập

Bảng mô tả lỗi chuẩn được đồng bộ với `src/rehab_mtl/inference/error_descriptions.json`:

| Kí hiệu | `Error1` | `Error2` | `Error3` |
| :---: | :--- | :--- | :--- |
| **`CTK`** | Lỗi loại 1 của bài CTK | Lỗi loại 2 của bài CTK | Lỗi loại 3 của bài CTK |
| **`ELK`** | Tay đối diện không giữ dọc theo thân | Thân chưa nghiêng đủ | Tay phía trên chưa gập đúng |
| **`RTK`** | Hai tay nâng chưa đủ cao | Mức xoay thân chưa đủ | Thân bị nghiêng sang bên |
| **`SFL`** | Biên độ nâng vai trái ra trước chưa đủ cao | Thân mình bị nghiêng hoặc ngửa bù trừ khi nâng tay | Khuỷu tay trái gập quá mức hoặc tay phải không giữ yên |
| **`SFR`** | Biên độ nâng vai phải ra trước chưa đủ cao | Thân mình bị nghiêng hoặc ngửa bù trừ khi nâng tay | Khuỷu tay phải gập quá mức hoặc tay trái không giữ yên |
| **`SAL`** | Biên độ dang vai trái sang ngang chưa đủ cao | Thân mình bị nghiêng sang bên bù trừ khi dang tay | Khuỷu tay trái không duỗi thẳng hoặc tay phải di chuyển |
| **`SAR`** | Biên độ dang vai phải sang ngang chưa đủ cao | Thân mình bị nghiêng sang bên bù trừ khi dang tay | Khuỷu tay phải không duỗi thẳng hoặc tay trái di chuyển |
| **`SFE`** | Hai tay nâng qua đầu chưa đạt biên độ yêu cầu | Lưng bị ưỡn hoặc thân nghiêng bù trừ khi nâng hai tay | Hai tay nâng không đều hoặc khuỷu tay gập quá mức |

*(Ngoài 3 mã lỗi chính, hệ thống còn có mã `Other` — Lỗi khác, và `none` — Không có lỗi).*

---

## 5. Tham Chiếu Kỹ Thuật & Cách Dùng Kí Hiệu Khi Chạy Đánh Giá

- **Ánh xạ lớp trong code:** `EXERCISE_TO_ID` và `IRDS_GESTURE_TO_EXERCISE` tại `src/rehab_mtl/datasets/label_maps.py`.
- **Tên hiển thị & mô tả lỗi:** `src/rehab_mtl/inference/error_descriptions.json`.
- **Chạy kiểm thử với webcam hoặc video:** truyền kí hiệu bài tập vào tham số `--exercise`:

```powershell
# Bài tập KERAAL
.venv\Scripts\python.exe scripts\assess_exercise.py --source 0 --exercise ELK

# Bài tập mới từ IntelliRehabDS (SFL, SFR, SAL, SAR, SFE)
.venv\Scripts\python.exe scripts\assess_exercise.py --source 0 --exercise SFL
.venv\Scripts\python.exe scripts\assess_exercise.py --source video.mp4 --exercise SFE --no-display
```
