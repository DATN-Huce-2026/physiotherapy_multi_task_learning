# Tài Liệu Đặc Tả Nghiệp Vụ Hệ Thống Phục Hồi Chức Năng Ứng Dụng AI

Tài liệu này mô tả các phân hệ và nghiệp vụ cốt lõi cho hệ thống hỗ trợ tập vật lý trị liệu tại nhà gồm **Ứng dụng cho Người tập (Bệnh nhân)**, **Trang quản trị cho Bác sĩ / KTV vật lý trị liệu** và **Quản trị hệ thống (Admin)**, tích hợp trực tiếp với model AI đánh giá động tác đa tác vụ.

> **Tài liệu liên quan:**
> - Danh mục 8 bài tập & kí hiệu: [danh_sach_bai_tap.md](danh_sach_bai_tap.md)
> - Đặc tả kỹ thuật Input/Output của Model AI: [model_io_specification.md](model_io_specification.md)

---

## 1. Tổng Quan Phân Hệ & Năng Lực AI Nền Tảng

Hệ thống được thiết kế xoay quanh năng lực thực tế của model AI hiện tại:
- Hỗ trợ nhận diện và đánh giá **8 bài tập phục hồi chức năng** (`CTK`, `ELK`, `RTK`, `SFL`, `SFR`, `SAL`, `SAR`, `SFE`).
- Hỗ trợ **2 chế độ chấm điểm theo từng lần tập (rep)**: trực tiếp qua Camera (*Near Real-time per Attempt*) và gửi file Video Clip (*Offline*).
- Đầu ra chuẩn hóa cho mỗi rep: trạng thái **ĐÚNG/SAI** (`passed`/`verdict`), **điểm số 0–100** (`score`, `grade`), **loại lỗi** (`error_type` + mô tả tiếng Việt), **bộ phận cơ thể sai** (`body_part`), **mức độ nghiêm trọng** (`severity`: nhẹ/nặng) và cảnh báo nhẹ (`warnings`).

```mermaid
flowchart LR
    D[Bác sĩ / KTV - Web Portal] -->|Giao phác đồ & cấu hình bài tập| BE[Backend API & Database]
    P[Bệnh nhân - Mobile/Web App] -->|Nhận lịch tập & gửi video/skeleton| BE
    BE -->|Chấm điểm từng rep| AI[AI Assessment Service]
    AI -->|Điểm, Đúng/Sai, Lỗi chi tiết| BE
    BE -->|Hiển thị phản hồi tức thì| P
    BE -->|Báo cáo tiến độ & cảnh báo lâm sàng| D
```

---

## 2. Nghiệp Vụ App Dành Cho Người Tập / Bệnh Nhân

### 2.1. Tài khoản & Hồ sơ sức khỏe cá nhân
- Đăng ký / Đăng nhập, quản lý thông tin cá nhân.
- Xem hồ sơ phục hồi tóm tắt: chẩn đoán, mục tiêu điều trị, bác sĩ phụ trách và các lưu ý an toàn riêng từ bác sĩ (ví dụ: *tránh nâng vai quá 90° nếu thấy đau nhói*).

### 2.2. Lịch tập & Danh sách bài được giao (Phác đồ hằng ngày)
- Xem danh sách bài tập bác sĩ giao theo ngày / tuần: tên bài, kí hiệu (`CTK`, `ELK`, `RTK`, `SFL`, `SFR`, `SAL`, `SAR`, `SFE`), số rep mục tiêu, số hiệp (sets), thời gian nghỉ giữa các hiệp và ghi chú của bác sĩ.
- Theo dõi trạng thái hoàn thành từng bài (*Chưa tập / Đang tập / Hoàn thành*).

### 2.3. Hướng dẫn trước khi tập & Kiểm tra góc camera
- Xem video mẫu / hình ảnh minh họa động tác chuẩn và các lỗi sai thường gặp của bài tập.
- Màn hình căn chỉnh camera: kiểm tra khung hình có thấy rõ 14 khớp chính (`visible_ratio >= 70%`) trước khi bắt đầu buổi tập để hạn chế clip bị bỏ qua.

### 2.4. Chế độ tập có AI chấm điểm
- **Chế độ Tập trực tiếp qua Camera (Near Real-time per rep):**
  - Tự động phát hiện và đếm từng rep (*giữ yên tư thế chuẩn bị → thực hiện động tác → trở về tư thế ban đầu*).
  - Ngay sau mỗi rep, hiển thị kết quả ĐÚNG/SAI, điểm 0–100, bộ phận sai và gợi ý sửa động tác bằng văn bản hoặc giọng nói (*ví dụ: "Thân chưa nghiêng đủ — bộ phận: cột sống / thân"*).
- **Chế độ Quay / Tải video clip lên chấm (Offline):**
  - Phù hợp khi thiết bị cấu hình thấp hoặc kết nối mạng không ổn định; người tập quay clip rồi gửi lên hệ thống để AI phân tích và trả báo cáo từng rep.

### 2.5. Khảo sát triệu chứng sau buổi tập
- Ghi nhận cảm giác sau khi hoàn thành phiên tập: mức độ đau theo thang VAS (0–10), mức độ mệt mỏi, vị trí đau và ghi chú tự do gửi cho bác sĩ.

### 2.6. Theo dõi tiến độ & Nhắc lịch
- Xem lịch sử các buổi tập, biểu đồ điểm trung bình theo ngày, tỉ lệ rep đúng và chuỗi ngày tập liên tiếp (streak).
- Nhận thông báo nhắc giờ tập hằng ngày và thông báo khi bác sĩ cập nhật phác đồ hoặc gửi nhận xét mới.

---

## 3. Nghiệp Vụ Trang Quản Trị Cho Bác Sĩ / KTV Vật Lý Trị Liệu

### 3.1. Quản lý danh sách bệnh nhân
- Thêm mới, tìm kiếm, gán bệnh nhân phụ trách.
- Lọc nhanh theo trạng thái cần chú ý: bỏ tập nhiều ngày, điểm trung bình thấp, mắc nhiều lỗi nặng (`LargeError`), hoặc báo đau mức cao.
- Xem hồ sơ chi tiết bệnh nhân: chẩn đoán, tiền sử chấn thương, mục tiêu phục hồi và toàn bộ lịch sử phác đồ.

### 3.2. Quản lý thư viện bài tập
- Quản lý danh mục **8 bài tập chuẩn có AI hỗ trợ** kèm kí hiệu, video mẫu, hướng dẫn kỹ thuật và bảng mô tả lỗi (`Error1`, `Error2`, `Error3`).
- Bổ sung ghi chú lâm sàng hoặc bài tập hướng dẫn bổ trợ không cần AI chấm (nếu cần).

### 3.3. Tạo & Giao phác đồ tập luyện (Exercise Prescription)
- Chọn bài tập từ thư viện, cấu hình số rep/hiệp, số hiệp/buổi, tần suất (hằng ngày / thứ 2-4-6...) và khoảng thời gian áp dụng (từ ngày – đến ngày).
- Tùy chỉnh ngưỡng chấm điểm riêng cho từng bệnh nhân theo giai đoạn phục hồi (ví dụ: điều chỉnh `pass_score` thấp hơn ở giai đoạn đầu rồi tăng dần).
- Lưu và tái sử dụng **Mẫu phác đồ (Template)** theo nhóm bệnh lý phổ biến (ví dụ: *Phục hồi khớp vai giai đoạn 1*) để giao nhanh cho nhiều bệnh nhân.

### 3.4. Giám sát kết quả tập & Phân tích lỗi sai từ AI
- **Dashboard tổng quan theo bệnh nhân:** tỉ lệ tuân thủ lịch tập, điểm trung bình, số rep đúng / tổng số rep, xu hướng tiến bộ theo tuần.
- **Thống kê lỗi lặp lại nhiều nhất:** phân tích theo từng bài tập xem bệnh nhân hay mắc lỗi nào (`Error1`/`Error2`/`Error3`), vùng cơ thể nào thường sai (`Spine`, `LeftArm`, `RightArm`, `BothArms`) và tỉ lệ `SmallError` vs `LargeError`.
- **Xem lại chi tiết phiên tập:** xem bảng kết quả từng rep (JSON đánh giá từ AI) và phát lại video clip đã ghi (nếu bật lưu trữ) để bác sĩ kiểm chứng lâm sàng.

### 3.5. Cảnh báo lâm sàng & Phản hồi điều chỉnh
- Nhận cảnh báo tự động khi bệnh nhân:
  - Bỏ tập quá số ngày quy định.
  - Điểm số giảm đột ngột hoặc liên tục mắc lỗi nặng (`LargeError`).
  - Báo mức độ đau cao sau buổi tập (ví dụ: VAS ≥ 7).
- Gửi nhận xét / lời khuyên trực tiếp cho bệnh nhân sau buổi tập và cập nhật nhanh phác đồ (giảm số rep, đổi sang bài nhẹ hơn).

---

## 4. Nghiệp Vụ Quản Trị Hệ Thống (Admin)

- **Quản lý người dùng & Phân quyền (RBAC):** tạo/khóa tài khoản Bác sĩ, Bệnh nhân, Admin; phân quyền truy cập dữ liệu theo đúng bác sĩ phụ trách.
- **Quản lý cấu hình Model AI:** chọn phiên bản checkpoint đang chạy (ví dụ `Model v12` / `Model v13`), cấu hình tham số mặc định (`pass_score`, `min_error_confidence`, `quality_weight`, `scoring_mode`).
- **Giám sát vận hành & Log AI:** theo dõi thời gian xử lý mỗi clip, tỉ lệ clip bị từ chối do thiếu khung xương hoặc sai bài, nhật ký lỗi hệ thống.

---

## 5. Phạm Vi MVP Đề Xuất Cho Đồ Án Tốt Nghiệp

Để tối ưu thời gian triển khai và thể hiện rõ giá trị cốt lõi của hệ thống AI, đề xuất ưu tiên hoàn thiện **5 luồng nghiệp vụ chính** trước:

| Thứ tự | Luồng nghiệp vụ MVP | Phân hệ | Mục tiêu kiểm chứng |
| :---: | :--- | :--- | :--- |
| **1** | Quản lý bệnh nhân & Giao bài tập (chọn từ 8 bài + số rep/hiệp) | Doctor Portal | Bác sĩ tạo được phác đồ và gán cho bệnh nhân |
| **2** | Xem danh sách bài được giao & hướng dẫn động tác | Patient App | Bệnh nhân biết rõ hôm nay cần tập bài nào, bao nhiêu rep |
| **3** | Tập qua Camera hoặc Upload Video → AI chấm từng rep | Patient App + AI | Trả về Đúng/Sai, điểm 0–100, loại lỗi, bộ phận sai, mức độ |
| **4** | Lưu lịch sử buổi tập & tổng hợp kết quả | Backend | Lưu tổng rep, rep đúng, điểm trung bình, danh sách lỗi theo phiên |
| **5** | Bác sĩ xem báo cáo tiến độ, thống kê lỗi & gửi nhận xét | Doctor Portal | Bác sĩ theo dõi được chất lượng tập tại nhà và phản hồi kịp thời |

### Tính năng mở rộng (Giai đoạn sau MVP)
- Mẫu phác đồ (Template) tái sử dụng nhanh.
- Hệ thống thông báo đẩy (Push Notification) nhắc lịch tập & cảnh báo đau tự động.
- Phản hồi bằng giọng nói (Text-to-Speech) theo thời gian thực khi bệnh nhân đang tập.
- Lưu trữ video clip để bác sĩ xem lại song song với timeline góc khớp.
