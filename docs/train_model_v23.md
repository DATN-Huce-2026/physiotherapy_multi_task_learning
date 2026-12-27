# Train Model v23

**Mục tiêu:** model tự phân biệt đúng/sai trên webcam, không cần luật viết tay khi chấm.

**Khác v22:**

- **Dữ liệu train có thêm lỗi tổng hợp.** `src/rehab_mtl/datasets/synthetic_errors.py` lấy lần tập đúng, chỉnh khung xương thành từng lỗi (nâng tay chưa đủ, nghiêng người, hai tay lệch...) rồi thêm nhiễu giống webcam. Phần này chỉ chạy lúc chuẩn bị dữ liệu train. Khi chấm, chỉ có model quyết định.
- **Có thêm lần tập webcam thật của nhóm** (43 lần tập, 5 người).
- **Bộ mã hoá thời gian là tích chập** (`temporal_encoder="conv"`) thay cho GRU. `load_model` tự nhận ra loại model, các bản cũ vẫn dùng được.
- **Đã bỏ luật hình học** (`rule_checks`) khỏi dự án. Kết quả chấm do model quyết định.

Dữ liệu gốc (KERAAL, KIMORE, IntelliRehabDS, video, thư mục `data/`) chỉ được đọc, không bị sửa.

> **Lưu ý:** code trong `scripts/webcam_model/` đã chuyển sang v24 (thêm ELK Error3). Code đúng của v23 được lưu ở `artifacts/Model v23/code_snapshot/`.

## Nhãn nào được dùng

| Nguồn | Cách dùng |
|---|---|
| KERAAL CTK | Giữ mọi nhãn |
| KERAAL RTK | Giữ Correct, Error1, Error3. Bỏ nhãn Error2 vì các clip này vẫn xoay khoảng 31°, bằng video đúng của nhóm |
| KERAAL ELK | Giữ Correct. Lỗi được sinh tổng hợp |
| IRDS SFE | Giữ Correct và Error1. Bỏ nhãn của clip "đúng" có hai khuỷu lệch quá 12° (41/185 clip) |
| Webcam | Bỏ nhãn đúng/sai của 4 video RTK chưa chốt (Tu01, Tu02, Tú03, Danh01) và mọi video ELK Error3 |

Clip bị bỏ nhãn vẫn được dùng để học nhận diện tên bài. Split test của KERAAL và IRDS không được dùng khi train, kể cả để sinh lỗi.

**ELK Error3 chưa được train.** Định nghĩa của KERAAL là "tay phía trên chưa gập đúng", trong khi video đúng của nhóm có tay gần như thẳng. Nhóm cần chốt định nghĩa trước.

## Bước 1: Chuẩn bị dữ liệu (chạy trên máy có dữ liệu và video)

```bash
python scripts/webcam_model/prepare_clips.py --part real --keraal-root <KERAAL> --irds-root <IntelliRehabDS> --kimore-root <KIMORE>
python scripts/webcam_model/prepare_clips.py --part webcam --video-dir "<Video test bài tập>"
```

Kết quả là `real_clips.npz` và `webcam_clips.npz` trong `outputs/webcam_model/`. Khi có video mới, chỉ cần chạy lại lệnh thứ hai.

## Bước 2: Train

Trên máy có GPU:

```bash
python scripts/webcam_model/train.py --output-dir "artifacts/Model v23"
```

Trên Colab, tải hai file `.npz` lên Drive (thư mục `webcam_model`), clone nhánh có code v23, chạy `pip install -e .`, rồi:

```python
!python scripts/webcam_model/train.py \
    --clip-dir '/content/drive/MyDrive/ĐỒ ÁN TỐT NGHIỆP/webcam_model' \
    --output-dir '/content/drive/MyDrive/ĐỒ ÁN TỐT NGHIỆP/Model v23'
```

Script không ghi đè checkpoint có sẵn, trừ khi thêm `--overwrite`.

## Bước 3: Đánh giá trên người model chưa gặp

Bản dùng thật được train trên cả 5 người trong video, nên **điểm của nó trên chính các video này không phải là độ chính xác thật**. Để đo đúng, train lần lượt các bản loại từng người ra rồi chấm người đó:

```bash
python scripts/webcam_model/train.py --cross-validate --seed 0 --output-dir outputs/webcam_model/cv
python scripts/webcam_model/train.py --cross-validate --seed 1 --output-dir outputs/webcam_model/cv
python scripts/webcam_model/train.py --cross-validate --seed 2 --output-dir outputs/webcam_model/cv
python scripts/webcam_model/cross_validate.py --runs outputs/webcam_model/cv --seeds 0 1 2 --detail --video-dir "<Video test bài tập>"
```

Chấm một bản cũ để so sánh: thay `--runs ... --seeds ...` bằng `--model "artifacts/Model v22/best_model.pt"`.

## Kết quả (27/12/2026)

38 video webcam. v23 được chấm bằng các bản **không train trên người trong video**, lấy trung bình 3 lần train.

| | v22 | v23 |
|---|---|---|
| Phán đúng/sai, mọi video | 20/38 | 27,3/38 |
| Phán đúng/sai, nhãn đã chốt | 18/31 | 27,3/31 |
| ELK / RTK / SFE | 7/15, 7/13, 6/10 | 10,3/15, 9/13, 8/10 |
| Video đúng được chấm đúng | 13/17 | 11,3/17 |
| Video lỗi bị phát hiện | 7/21 | 16/21 |
| Nói đúng loại lỗi | 4/17 | 12/17 |

"Nhãn đã chốt" là không tính 4 video RTK và 3 video ELK Error3 nêu ở trên. v23 sai cả 7 video này theo nhãn hiện tại.

Bản dùng thật (`artifacts/Model v23`, `--seed 0`, train trên cả 5 người) đạt 31/38 và 31/31 trên các video này. Đây là video nó đã học nên không được dùng làm độ chính xác.

Split test của KERAAL/IRDS, cho biết trước tên bài:

| | Lần tập đúng được chấm đúng (v22 → v23) | Lần tập lỗi bị phát hiện (v22 → v23) |
|---|---|---|
| CTK | 28/31 → 31/31 | 36/52 → 39/52 |
| ELK | 3/17 → 15/17 | 54/60 → 18/60 |
| RTK | 0/28 → 28/28 | 53/53 → 22/53 |
| SFE | 32/32 → 29/32 | 0/3 → 1/3 |

v22 phát hiện nhiều lỗi ELK và RTK hơn vì nó gần như chấm mọi lần tập là sai.

## Hạn chế

- Bộ sinh lỗi được chỉnh nhiều vòng khi nhìn kết quả trên chính 38 video này, nên 27,3/38 có thể hơi lạc quan. Cần video của người mới để xác nhận.
- ELK trên KERAAL test: v23 bỏ sót 42/60 lần tập lỗi. Một phần do nhãn KERAAL khác định nghĩa của nhóm, một phần là bỏ sót thật.
- Khi Quan không có trong tập train, `SFE-Quan-Correct` bị chấm thành Error2: khung xương của nó gần giống `SFE-Quan-Error2`.

## Quay thêm video

- Người chỉ để test: 2-3 người, không bao giờ đưa vào train. Người để train: 5-7 người.
- Mỗi người tập từng bài: 2-3 lần đúng và mỗi loại lỗi 2 lần, có cả lỗi nhẹ lẫn lỗi rõ.
- Đặt tên file có bài, tên người và nhãn, ví dụ `SFE-An-Error2.mp4`.
