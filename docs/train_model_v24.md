# Train Model v24

**v24 không học video nào của nhóm.** Model chỉ học KERAAL, IRDS, KIMORE và các lần tập tổng hợp tạo từ những bộ này. Toàn bộ video trong `Video test bài tập` chỉ dùng để test.

## Khác v23

- **Không dùng video của nhóm để train.** Đây là mặc định của script. Muốn thêm thì phải ghi rõ `--webcam`, và khi đó không dùng các video này để test bản đó được nữa.
- **Có học ELK Error3.** ELK đúng là tay phía trên duỗi thẳng khi nâng, rồi gập qua đầu lúc nghiêng (khuỷu khoảng 110-135°). Tay vẫn gần thẳng lúc nghiêng là Error3.
- **Đã bỏ luật hình học** (`rule_checks`) khỏi dự án.

## Nhãn nào được dùng

| Nguồn | Cách dùng |
|---|---|
| KERAAL CTK | Giữ mọi nhãn |
| KERAAL RTK | Giữ Correct, Error1, Error3 |
| KERAAL ELK | Giữ Correct, trừ 2/43 clip có tay thẳng. Lỗi được sinh tổng hợp, vì clip Error3 của KERAAL vẫn gập tay |
| IRDS SFE | Giữ Error1 và Correct, trừ 41/185 clip có hai khuỷu lệch quá 12° |

Clip bị bỏ nhãn vẫn dùng để học tên bài. Split test của KERAAL và IRDS không dùng khi train.

## Cách train

```bash
python scripts/webcam_model/prepare_clips.py --part real --keraal-root <KERAAL> --irds-root <IntelliRehabDS> --kimore-root <KIMORE>
python scripts/webcam_model/train.py --output-dir "artifacts/Model v24"
```

Trên Colab, tải `outputs/webcam_model/real_clips.npz` lên Drive, clone nhánh có code v24, chạy `pip install -e .`, rồi:

```python
!python scripts/webcam_model/train.py \
    --clip-dir '/content/drive/MyDrive/ĐỒ ÁN TỐT NGHIỆP/webcam_model' \
    --output-dir '/content/drive/MyDrive/ĐỒ ÁN TỐT NGHIỆP/Model v24'
```

## Cách test

```bash
python scripts/webcam_model/cross_validate.py --model "artifacts/Model v24/best_model.pt" --detail --video-dir "<Video test bài tập>"
```

Dòng "Tổng, nhãn đã chốt" không tính 4 video RTK chưa rõ nhãn và 5 video ELK cũ tập chưa đúng. `ELK-VIDEO02` và `ELK (1)/ELK-VIDEO-correct` là cùng một video nên bị đếm hai lần; bảng dưới đã trừ ra.

## Kết quả (27/12/2026)

33 video của nhóm:

| | v22 | v24 chính thức (`--seed 0`) | v24, trung bình 3 lần train |
|---|---|---|---|
| ELK | 3/14 | 13/14 | 12,7/14 |
| RTK | 6/9 | 9/9 | 8,7/9 |
| SFE | 6/10 | 6/10 | 7/10 |
| **Phán đúng/sai** | **15/33** | **28/33** | **28,3/33** |

Split test của KERAAL/IRDS, cho biết trước tên bài:

| | Lần tập đúng được chấm đúng (v22 → v24) | Lần tập lỗi bị phát hiện (v22 → v24) |
|---|---|---|
| CTK | 28/31 → 31/31 | 36/52 → 37/52 |
| ELK | 3/17 → 14/17 | 54/60 → 27/60 |
| RTK | 0/28 → 28/28 | 53/53 → 24/53 |
| SFE | 32/32 → 30/32 | 0/3 → 1/3 |

v22 phát hiện nhiều lỗi ELK và RTK hơn vì nó gần như chấm mọi lần tập là sai.

## Hạn chế

- **SFE còn yếu:** cả 4 video "nghiêng người ra sau" và "hai tay không đều" đều bị chấm là đúng.
- **Bỏ sót lỗi trên KERAAL:** hơn một nửa lần tập lỗi ELK và RTK. Một phần do nhãn KERAAL khác định nghĩa của nhóm, một phần là bỏ sót thật.
- **Điểm có thể hơi lạc quan.** Model không học video của nhóm, nhưng cách sinh lỗi và ranh giới Error3 được chỉnh khi đã xem kết quả trên các video này. Cần 2-3 người hoàn toàn mới, chấm một lần, để có số chắc chắn.
- **4 video RTK chưa rõ nhãn** (Tu01, Tu02, Tú03, Danh01): vai chỉ xoay khoảng 4-9°, v24 chấm cả 4 là Error2.
