# Train Model v21 trên Colab (bộ góc `angles_v3_17`)

Model v21 dùng bộ đặc trưng mới `angles_v3_17` (17 góc). Bộ này thêm góc **nâng tay**, **ngả thân trước/sau có dấu** và **xoay vai**, đồng thời bỏ góc `spine_flexion` (trên webcam góc này luôn ~180°). Checkpoint mới lưu kèm tên bộ đặc trưng. Code mới **từ chối** checkpoint cũ (Model v20 trở về trước) thay vì âm thầm cho kết quả sai. Muốn chạy lại v20 thì dùng commit `0517fe7`.

Các thay đổi khi train:

- Chọn checkpoint tốt nhất và dừng sớm theo **macro-F1 của các head lỗi** trên tập val (`--selection-metric error_f1`, mặc định), không theo val loss.
- Trọng số lớp theo từng bài mạnh hơn (`--class-weight-power 0.75`, `--class-weight-max 6`). Các head lỗi không còn dồn về lớp chiếm đa số (ví dụ SFE có 153 mẫu Correct nhưng chỉ 7 mẫu Error1).
- Nhãn giả SFE (IntelliRehabDS) được tính lại theo góc nâng tay và ngưỡng tương đối so với người khỏe. Vì vậy **phải dựng lại manifest IRDS trước khi train**.

## 1. Lấy code

```python
from google.colab import drive
drive.mount('/content/drive')

!git clone -b fix/webcam-arm-elevation-eval https://github.com/quantpn/physiotherapy_multi_task_learning.git
%cd physiotherapy_multi_task_learning
!pip install -q -e .
```

Colab đã có sẵn torch và scipy. Khi train **không cần** mediapipe.

## 2. Đường dẫn dữ liệu

Sửa lại cho đúng thư mục trên Drive của bạn:

```python
KERAAL = "/content/drive/MyDrive/DATN/KERAAL"
IRDS   = "/content/drive/MyDrive/DATN/IntelliRehabDS"
KIMORE = "/content/drive/MyDrive/DATN/KIMORE"
```

Nếu zip được giải nén lồng một cấp (`KERAAL/KERAAL/group1A`...), script train tự nhận ra.

## 3. Dựng lại nhãn SFE (bắt buộc)

```python
!python scripts/IntelliRehabDS/build_intelli_rehab_manifest.py --irds-root "$IRDS"
```

Lệnh này ghi đè 3 file trong `data/IntelliRehabDS/`. Kiểm tra phân bố nhãn mới:

```python
import pandas as pd
t = pd.read_csv("data/IntelliRehabDS/intelli_rehab_targets_preview.csv")
s = pd.read_csv("data/IntelliRehabDS/intelli_rehab_subject_split_preview.csv")
t = t.merge(s[["sample_id", "split"]], on="sample_id", how="left")
print(pd.crosstab(t["split"], t["exercise_error_class_target"]))
print(pd.crosstab(t["exercise_error_class_target"], t["global_evaluation_target"]))
```

Gửi lại bảng này. Nếu một lớp lỗi có dưới ~5 mẫu ở tập train, các ngưỡng cần chỉnh trước khi train tiếp.

## 4. (Nên làm) Thêm khung xương MediaPipe của KERAAL

Video test quay bằng webcam và được đo bằng MediaPipe, còn KERAAL đo bằng Kinect. Train thêm bản MediaPipe của chính các video KERAAL giúp thu hẹp khác biệt này. File `.npy` lưu toạ độ XYZ, không lưu góc. Vì vậy nếu bạn **đã trích** trước đây (thư mục `<KERAAL>/mediapipe_world`) thì dùng lại được, không phải trích lại.

Nếu chưa có, cài thêm thư viện rồi trích (chạy lâu):

```python
!pip install -q "mediapipe==0.10.14" opencv-python
!python scripts/keraal/extract_keraal_mediapipe.py --keraal-root "$KERAAL"
```

## 5. Train

```python
!python scripts/train_combined_mtl.py \
    --keraal-root "$KERAAL" --irds-root "$IRDS" --kimore-root "$KIMORE" \
    --keraal-skeleton-source kinect_and_mediapipe \
    --output-dir "artifacts/Model v21" \
    --device cuda
```

- Nếu không có file `.npy` MediaPipe thì bỏ dòng `--keraal-skeleton-source` (mặc định `kinect`).
- Đầu log in bảng `Per-exercise class weights`. Ở mỗi epoch, `Val Error F1` là chỉ số dùng để chọn model.
- Các tham số khác (`--epochs 45`, `--early-stopping 10`, ...) giữ nguyên mặc định.

Lưu kết quả về Drive để không mất khi Colab ngắt:

```python
!mkdir -p "/content/drive/MyDrive/DATN/models"
!cp -r "artifacts/Model v21" "/content/drive/MyDrive/DATN/models/"
!cp data/IntelliRehabDS/*.csv "/content/drive/MyDrive/DATN/models/Model v21/"
```

## 6. Đánh giá trên video test (chạy ở máy local)

Chép `best_model.pt`, `training_history.json` và `test_evaluation.json` về `artifacts/Model v21/`, rồi chạy:

```bash
python scripts/evaluate_labeled_videos.py --model "artifacts/Model v21" --video-dir "<thư mục Video test bài tập>"
```

Script đoán nhãn từ tên file. Để sửa nhãn, ghi file mẫu bằng `--write-labels-template labels.csv`, sửa cột `label` (`Correct`, `Error1`, `Error2`, `Error3`, `Other`, `Error`, `?` = bỏ qua), đặt file vào thư mục video (hoặc truyền `--labels`). Khung xương MediaPipe được cache trong `outputs/skeleton_cache`, nên lần chạy sau rất nhanh.

Mốc của Model v20 trên 38 video có nhãn (ELK/RTK/SFE): phán đúng 17/38 (45%). Con số này thấp hơn cả cách "luôn phán SAI" (55%).

| Bài | Phán đúng |
|---|---|
| ELK | 5/15 |
| RTK | 6/13 |
| SFE | 6/10 |
