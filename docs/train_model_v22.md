# Train Model v22

**Vì sao train lại:** Model v21 được train với `--input-dim 14`, nên mất 3 góc mới (nâng tay trái/phải, xoay vai). Ngoài ra nhãn SFE lúc đó bị lệch: gần như mọi lỗi đều thành Error1. Cả hai vấn đề đã được sửa trong code.

**Khác với lần trước:**

- **Không cần chạy `build_intelli_rehab_manifest.py` nữa.** Nhãn SFE mới đã được tạo sẵn và kiểm tra trong `data/IntelliRehabDS/`. Tập train có Correct 161, Error1 13, Error2 4, Error3 12.
- Lệnh train **bỏ hẳn `--input-dim`**. Mặc định là 17 góc. Nếu để `--input-dim 14`, script sẽ báo lỗi và dừng.

## Bước 1: Lấy code mới

Chạy các cell cũ như bình thường: mount Drive, clone hoặc `git pull`, `pip install -e .`, giải nén KERAAL / KIMORE / IntelliRehabDS. Sau đó kiểm tra đúng commit:

```python
%cd /content/physiotherapy_multi_task_learning
!git pull
!git log -1 --oneline
```

Commit mới nhất phải là bản đã merge PR sửa nhãn SFE.

## Bước 2: Train

```python
!python scripts/train_combined_mtl.py \
    --keraal-root /content/KERAAL/KERAAL \
    --keraal-manifest data/keraal/keraal_manifest.csv \
    --keraal-targets data/keraal/keraal_targets_preview.csv \
    --keraal-splits data/keraal/keraal_subject_split_preview.csv \
    --keraal-skeleton-source kinect_and_mediapipe \
    --keraal-mediapipe-dir '/content/drive/MyDrive/ĐỒ ÁN TỐT NGHIỆP/keraal_mediapipe_world' \
    --keraal-exercises CTK ELK RTK \
    --kimore-root /content/KIMORE \
    --kimore-manifest data/kimore/kimore_manifest.csv \
    --kimore-targets data/kimore/kimore_targets_preview.csv \
    --kimore-splits data/kimore/kimore_subject_split_preview.csv \
    --irds-root /content/IntelliRehabDS \
    --irds-manifest data/IntelliRehabDS/intelli_rehab_manifest.csv \
    --irds-targets data/IntelliRehabDS/intelli_rehab_targets_preview.csv \
    --irds-splits data/IntelliRehabDS/intelli_rehab_subject_split_preview.csv \
    --irds-exercises SFE \
    --target-length 90 \
    --exercise-conditioned \
    --use-error-branch \
    --condition-dropout 0.20 \
    --no-balanced-sampling \
    --sfe-error-oversample 2 \
    --epochs 60 \
    --early-stopping 12 \
    --batch-size 16 \
    --lr 0.001 \
    --weight-decay 0.0005 \
    --lr-scheduler plateau \
    --lr-patience 6 \
    --lr-factor 0.5 \
    --min-lr 0.00005 \
    --pooling mean \
    --augment \
    --preload \
    --use-class-weights \
    --device cuda \
    --output-dir '/content/drive/MyDrive/ĐỒ ÁN TỐT NGHIỆP/Model v22'
```

Lệnh này giống hệt cell Model v21, chỉ khác hai chỗ: **bỏ dòng `--input-dim 14`** và đổi thư mục ra thành `Model v22`.

Đầu log phải có dòng `Features: 17 dims`. Nếu thấy `14 dims` thì dừng lại.

## Bước 3: Gửi lại

- Thư mục `Model v22` trên Drive: `best_model.pt`, `training_history.json`, `test_evaluation.json`.
- Toàn bộ log của cell train.
