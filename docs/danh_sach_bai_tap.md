# Danh Mục Bài Tập Phục Hồi Chức Năng (Exercise Catalog)

Tài liệu này tổng hợp **4 bài tập phục hồi chức năng** có độ tách biệt hình thái cao nhất được hệ thống Multi-Task Learning hỗ trợ, bao gồm **3 bài tập gốc từ tập dữ liệu KERAAL** (`CTK`, `ELK`, `RTK`) và **1 bài tập nâng hai tay từ tập dữ liệu IntelliRehabDS** (`SFE`).

---

## 1. Bảng Tổng Hợp Kí Hiệu & Tên Bài Tập (4 lớp)

| ID (`class_id`) | Kí hiệu (`code`) | Tên bài tập hiển thị (`exercise_name`) | Tên tiếng Việt | Tên gốc (EN / FR) | Nguồn Dataset | Mã gốc trong Dataset | Số mẫu hợp lệ |
| :---: | :---: | :--- | :--- | :--- | :---: | :---: | :---: |
| `0` | **`CTK`** | `CTK - Che mặt (Cache-tête)` | Gập hai tay che mặt / chạm đầu | Hiding face (*Cache-tête*) | KERAAL | `CTK` | 288 |
| `1` | **`ELK`** | `ELK - Kéo giãn bên (Étirement latéral)` | Kéo giãn bên / Nghiêng thân mình | Lateral trunk tilt (*Étirement latéral*) | KERAAL | `ELK` | 272 |
| `2` | **`RTK`** | `RTK - Xoay thân (Rotation du tronc)` | Xoay thân mình | Trunk rotation (*Rotation du tronc*) | KERAAL | `RTK` | 281 |
| `3` | **`SFE`** | `SFE - Đan hai tay nâng lên cao (Shoulder Forward Elevation)` | Đan hai tay nâng thẳng lên cao | Shoulder Forward Elevation | **IntelliRehabDS** | Gesture `6` | 260 |

> **Tổng cộng:** 4 bài tập — **841 mẫu** nhãn lâm sàng từ KERAAL và **260 mẫu** hợp lệ từ IntelliRehabDS (tổng **1.101 mẫu** phân loại bài tập và lỗi).  
> **Lưu ý về KiMoRe:** Tập dữ liệu KiMoRe (156 mẫu) được dùng bổ trợ cho nhánh chấm điểm chất lượng chuyển động (`quality`), không thêm lớp mới vào danh mục 4 kí hiệu phân loại bài tập (`EXERCISE_TO_ID`).

---

## 2. Chi Tiết Động Tác & Khớp Vận Động Chính

| Kí hiệu | Nguồn | Tên bài tập | Mô tả động tác | Nhóm khớp / Bộ phận chính |
| :---: | :---: | :--- | :--- | :--- |
| **`CTK`** | KERAAL | Che mặt (*Cache-tête*) | Gập hai tay đưa lên che mặt / chạm đầu, sau đó hạ tay về tư thế ban đầu. | Cả hai tay (`BothArms`) |
| **`ELK`** | KERAAL | Kéo giãn bên (*Étirement latéral*) | Nghiêng thân mình sang một bên kết hợp nâng tay phía trên kéo giãn, tay đối diện giữ dọc thân. | Cột sống / thân (`Spine`), hai tay |
| **`RTK`** | KERAAL | Xoay thân (*Rotation du tronc*) | Nâng hai tay và xoay vặn thân trên sang trái/phải trong khi giữ thân thẳng, không nghiêng sang bên. | Cột sống / thân (`Spine`), cả hai tay (`BothArms`) |
| **`SFE`** | IntelliRehabDS (Gesture `6`) | Đan hai tay nâng lên cao (*Shoulder Forward Elevation*) | Đan hai tay vào nhau trước thân, giữ thẳng khuỷu tay và nâng đồng thời cả hai tay thẳng lên qua đầu rồi hạ về tư thế ban đầu. | `ShoulderLeft/Right`, `ElbowLeft/Right` (`BothArms`), `Spine` |

---

## 3. Danh Mục Lỗi (`Error1`, `Error2`, `Error3`) Theo Từng Bài Tập

Bảng mô tả lỗi chuẩn được đồng bộ với `src/rehab_mtl/inference/error_descriptions.json`:

| Kí hiệu | `Error1` | `Error2` | `Error3` |
| :---: | :--- | :--- | :--- |
| **`CTK`** | Hai tay đưa lên chưa đủ cao hoặc chưa đúng vị trí che mặt | Thân mình bị gập hoặc ngửa bù trừ khi đưa tay lên | Hai khuỷu tay chưa mở đều hoặc tư thế hai tay không đối xứng |
| **`ELK`** | Tay đối diện không giữ dọc theo thân | Thân chưa nghiêng đủ | Tay phía trên chưa gập đúng |
| **`RTK`** | Hai tay nâng chưa đủ cao | Mức xoay thân chưa đủ | Thân bị nghiêng sang bên |
| **`SFE`** | Hai tay nâng qua đầu chưa đạt biên độ yêu cầu | Lưng bị ưỡn hoặc thân nghiêng bù trừ khi nâng hai tay | Hai tay nâng không đều hoặc khuỷu tay gập quá mức |

*(Ngoài 3 mã lỗi chính, hệ thống còn có mã `Other` — Lỗi khác, và `none` — Không có lỗi).*

---

## 4. Tham Chiếu Kỹ Thuật & Cách Dùng Kí Hiệu Khi Chạy Đánh Giá

- **Ánh xạ lớp trong code:** `EXERCISE_TO_ID` và `IRDS_GESTURE_TO_EXERCISE` tại `src/rehab_mtl/datasets/label_maps.py`.
- **Tên hiển thị & mô tả lỗi:** `src/rehab_mtl/inference/error_descriptions.json`.
- **Chạy kiểm thử với webcam hoặc video:** truyền kí hiệu bài tập vào tham số `--exercise`:

```powershell
# Chấm webcam hoặc video đơn lẻ (CTK, ELK, RTK, SFE)
.venv\Scripts\python.exe scripts\assess_exercise.py --source 0 --exercise ELK
.venv\Scripts\python.exe scripts\assess_exercise.py --source video.mp4 --exercise SFE --no-display

# Chạy test hàng loạt thư mục video_test (tự động lọc các bài model hỗ trợ)
.venv\Scripts\python.exe scripts\test_all_videos.py
```
