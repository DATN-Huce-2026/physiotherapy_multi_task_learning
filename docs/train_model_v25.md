# Train Model v25

v25 giống [v24](train_model_v24.md) về dữ liệu, nhãn và cách train. Chỉ khác **cách sinh lỗi SFE**. Model vẫn không học video nào của nhóm.

## Thay đổi ở SFE

| Trước (v24) | v25 |
|---|---|
| Ngả người cùng lúc với nâng tay | Một nửa số lần tập nâng tay trước rồi mới ngả người |
| Nhiễu hai tay lớn, bài đúng cũng lệch khuỷu tới 17° | Giảm nhiễu hai tay, bài đúng lệch khoảng 1-9° (video đúng thật lệch 3-5°) |
| Error3 giữ hai tay cao như bài đúng | Hai tay đan nhau nên khi một khuỷu gập, cả hai tay có thể thấp xuống |

## Train và test

```bash
python scripts/webcam_model/train.py --output-dir "artifacts/Model v25"
python scripts/webcam_model/cross_validate.py --model "artifacts/Model v25/best_model.pt" --detail --video-dir "<Video test bài tập>"
```

Lệnh Colab giống v24, chỉ đổi thư mục ra thành `Model v25`. Code đúng của v24 nằm ở `artifacts/Model v24/code_snapshot/`.

## Kết quả (27/12/2026)

33 video của nhóm, không tính video chưa rõ nhãn và video trùng:

| | v22 | v24 | v25 (`--seed 0`) | v25, trung bình 3 lần train |
|---|---|---|---|---|
| ELK | 3/14 | 13/14 | 12/14 | 12/14 |
| RTK | 6/9 | 9/9 | 9/9 | 9/9 |
| SFE | 6/10 | 6/10 | 9/10 | 9,7/10 |
| **Phán đúng/sai** | **15/33** | **28/33** | **30/33** | **30,7/33** |

Split test của KERAAL/IRDS, cho biết trước tên bài (v24 → v25):

| | Lần tập đúng được chấm đúng | Lần tập lỗi bị phát hiện |
|---|---|---|
| CTK | 31/31 → 31/31 | 37/52 → 37/52 |
| ELK | 14/17 → 12/17 | 27/60 → 30/60 |
| RTK | 28/28 → 28/28 | 24/53 → 23/53 |
| SFE | 30/32 → 30/32 | 1/3 → 1/3 |

## Hạn chế

- **Điểm SFE lạc quan hơn thực tế.** Cách sinh lỗi được sửa sau khi đo chính các video SFE này. Model không học chúng, nhưng cần video SFE của người mới để xác nhận.
- **Hai video `ELK-Error-Sit-HoangTu` bị chấm là đúng.** Tay có gập và thân nghiêng khoảng 7-11°, nằm giữa vùng lỗi (tối đa 7°) và vùng đúng (từ 12°) của bộ sinh lỗi. Tên file không ghi loại lỗi.
- Các hạn chế khác giống v24.
