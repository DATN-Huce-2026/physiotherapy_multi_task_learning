# Kích hoạt venv và test model

Chạy các lệnh sau trong **PowerShell**. Dự án đã có `.venv` và các thư viện cần thiết.

## 1. Kích hoạt môi trường

```powershell
cd D:\DATN\physiotherapy_multi_task_learning
.\.venv\Scripts\Activate.ps1
```

Nếu bị chặn chạy script, chạy rồi kích hoạt lại:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 2. Test bằng webcam

```powershell
python scripts/assess_exercise.py --source 0 --exercise CTK --model "artifacts/Model v12/best_model.pt"
```

- Để camera thấy toàn thân, giữ yên để lấy tư thế ban đầu.
- Thực hiện động tác, trở về tư thế ban đầu và giữ yên để chấm.
- Nhấn `q` để thoát. Thêm `--webcam-mode manual` để dùng **Space** bắt đầu/kết thúc lần tập.

## 3. Test bằng video

Thay tên video và mã bài tập cho phù hợp:

```powershell
python scripts/assess_exercise.py --source "video_test/ten_video.mp4" --exercise CTK --video-mode clip --no-display --report "outputs/ket_qua_test.json"
```

- `--video-mode clip`: cả video là một lần tập; dùng `--video-mode auto` để tự tách nhiều lần tập.
- Bỏ `--no-display` để xem video khi chạy.
- Mã bài: `CTK`, `ELK`, `RTK`, `SFE`.
- Code tự động chọn checkpoint mới nhất (`Model v16/best_model.pt`, hoặc fallback `Model v15/best_model.pt`). Để thử phiên bản khác, thêm `--model "artifacts/Model v15/best_model.pt"`.

### Chạy test hàng loạt toàn bộ thư mục `video_test`

Khi train xong model mới và muốn test một lượt toàn bộ video trong `video_test` (tự động nhận mã bài từ tên thư mục con và xuất kết quả thành bảng):

```powershell
# Tự động dùng Model vX mới nhất trong artifacts/
python scripts/test_all_videos.py

# Hoặc chỉ định rõ phiên bản model cần test
python scripts/test_all_videos.py --model "artifacts/Model v15/best_model.pt"
```

Kết quả được tổng hợp vào thư mục `outputs/` (theo tên model, ví dụ `Model_v15`):
- `outputs/ket_qua_test_Model_v15.md`: bảng tổng hợp và chi tiết từng video, mở xem trực tiếp trong IDE.
- `outputs/ket_qua_test_Model_v15.csv`: bảng CSV chuẩn UTF-8 BOM, mở trực tiếp bằng Excel không lỗi tiếng Việt.
- `outputs/ket_qua_test_Model_v15.json`: dữ liệu chi tiết đầy đủ của tất cả các nhánh dự đoán.

Nếu kết quả là **CHƯA ĐỦ TIN CẬY**, xác suất nhận diện bài đang dưới 60%.
Lần tập này chưa được chấm đúng/sai, không có điểm và không tính vào số lần
“chấm được”. Ví dụ đang tập SFL nhưng model đoán ELK ở mức 48% thì chưa đủ
căn cứ để kết luận tập sai bài hoặc dùng mô tả lỗi của ELK.
Trong báo cáo JSON, `passed`, `score`, `grade`, `correctness`, `error` là `null`;
`failure_reason` là `low_exercise_confidence`, còn `warnings` ghi lý do.
Hãy chọn đúng `--exercise` và ghi đủ động tác với toàn thân trong khung hình.
Chọn mã bài không ép model nhận diện theo mã đó. Đây là hành vi của chế độ
`--exercise-mode verify` (mặc định).

### Kiểm thử lỗi ELK khi model nhận nhầm tên bài

Chọn chế độ `selected` để bỏ bước chặn do nhận diện bài và xem đánh giá theo ELK:

```powershell
python scripts/assess_exercise.py --source 0 --exercise ELK --exercise-mode selected --webcam-mode manual --report "outputs/elk_selected.json"
```

Dùng **Space** bắt đầu/kết thúc, thực hiện mỗi lỗi trong một lần tập riêng,
ít nhất 3 giây. Với video, thay `--source 0` bằng đường dẫn video và dùng
`--video-mode clip`.

- `Error1`: tay đối diện không giữ dọc theo thân.
- `Error2`: thân chưa nghiêng đủ.
- `Error3`: tay phía trên chưa gập đúng.

Ở chế độ này, `exercise` là bài đã chọn để diễn giải lỗi; `exercise_confidence`
là xác suất model gán cho bài đó. `predicted_exercise` và
`predicted_exercise_confidence` giữ tên bài model thực sự đoán và xác suất tương
ứng. Màn hình hiển thị `PROVISIONAL`, console và JSON có cảnh báo đánh giá tham khảo.

Đây chỉ là thay đổi hậu xử lý: dùng hiệu chỉnh và mô tả lỗi của ELK, không
truyền ELK vào mạng neural và không ép model phải báo sai. Nếu các nhánh lỗi
vẫn đoán đúng kỹ thuật hoặc nhầm Error1/2/3, cần kiểm tra video, dữ liệu và
mô hình; bỏ chặn nhận diện không bảo đảm phát hiện đúng lỗi. Muốn mô hình
đánh giá dựa trên bài được giao, cần thay đổi kiến trúc/huấn luyện và kiểm
chứng lại trên các lần tập có nhãn.

## 4. Kiểm thử mã nguồn và thoát venv

Kiểm thử mã nguồn (khác với chấm động tác bằng model):

```powershell
python -m unittest discover -s tests -t .
```

Thoát môi trường khi dùng xong:

```powershell
deactivate
```
