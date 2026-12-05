# Chiến lược lưu trữ file model (`.pt`) khi CI/CD bằng GitHub Actions

## 1. Bối cảnh hiện tại của dự án

- Các file model huấn luyện (`best_model.pt`) hiện nằm trong thư mục `artifacts/` (ví dụ `artifacts/Model v13/best_model.pt`, `artifacts/kimore_baseline/best_model.pt`, ...).
- Kích thước thực tế của mỗi file `best_model.pt` hiện khá nhẹ: khoảng **0.23 – 0.25 MB** (~230 KB).
- Toàn bộ thư mục `artifacts/` đang được liệt kê trong `.gitignore` để tránh đẩy các bản thử nghiệm local (`Model v7` – `Model v13`, log huấn luyện, kết quả đánh giá tạm) lên Git.

Khi triển khai CI/CD bằng **GitHub Actions** (chạy test, đóng gói Docker image, hoặc deploy service), pipeline cần truy cập được đúng phiên bản file `.pt` chính thức mà không làm phình lịch sử Git.

---

## 2. Bảng so sánh nhanh các phương án

| Tiêu chí | Phương án 1: GitHub Releases | Phương án 2: Object Storage (S3/R2/GCS) / Hugging Face Hub | Phương án 3: Commit 1 file production vào repo |
| :--- | :--- | :--- | :--- |
| **Độ phù hợp** | **Khuyên dùng nhất** cho đồ án & team nhỏ | Chuẩn Production / MLOps quy mô lớn | Nhanh nhất nếu model luôn `< 5 MB` |
| **Chi phí** | Miễn phí (file tới 2 GB) | Có gói free (R2, HF) hoặc trả phí theo dung lượng | Miễn phí |
| **Độ phức tạp setup** | Thấp (dùng sẵn `GITHUB_TOKEN`) | Trung bình – Cao (tạo bucket/repo, quản lý API key/IAM) | Rất thấp (zero setup) |
| **Quản lý phiên bản & Rollback** | Rất tốt (theo release tag `model-v13`, `model-v14`...) | Rất tốt (versioning / model registry) | Trung bình (theo Git commit) |
| **Ảnh hưởng dung lượng Git** | Không (repo luôn sạch) | Không (repo luôn sạch) | Có nhẹ (chấp nhận được với ~230 KB, nhưng không bền nếu model lớn lên) |

---

## 3. Chi tiết từng phương án

### Phương án 1: GitHub Releases *(Khuyên dùng nhất)*

**Ý tưởng:** Giữ nguyên `artifacts/` trong `.gitignore`. Mỗi khi chốt một phiên bản model chính thức để đưa vào hệ thống, tạo một **GitHub Release** (gắn tag như `model-v13`) và đính kèm file `best_model.pt` làm release asset.

**Cách tích hợp vào GitHub Actions:**
Sử dụng `gh release download` cùng `GITHUB_TOKEN` có sẵn trong runner (hoạt động tốt với cả repository private):

```yaml
jobs:
  build-and-test:
    runs-on: ubuntu-latest
    permissions:
      contents: read
    steps:
      - name: Checkout source code
        uses: actions/checkout@v4

      - name: Download production model from GitHub Release
        env:
          GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}
        run: |
          mkdir -p artifacts/production
          gh release download model-v13 \
            --pattern "best_model.pt" \
            --dir artifacts/production
```

**Ưu điểm:**
- Nằm hoàn toàn trong hệ sinh thái GitHub, không cần đăng ký thêm dịch vụ bên thứ ba.
- Quản lý phiên bản rõ ràng; khi cần rollback chỉ cần đổi tag (ví dụ từ `model-v13` về `model-v12`) hoặc truyền tag qua biến môi trường/GitHub Variables (`${{ vars.MODEL_VERSION }}`).
- Lịch sử Git luôn sạch, dễ mở rộng ngay cả khi model tăng lên vài trăm MB (giới hạn 2 GB/asset).

**Nhược điểm:**
- Mỗi lần chốt model mới cần thêm bước tạo Release và upload file `.pt` (có thể làm tay trên giao diện GitHub hoặc chạy 1 lệnh `gh release create`).

---

### Phương án 2: Object Storage (AWS S3 / Cloudflare R2 / GCS) hoặc Hugging Face Hub *(Chuẩn Production / MLOps)*

**Ý tưởng:** Đẩy file `.pt` lên một kho lưu trữ ngoài (private bucket trên S3/R2/GCS hoặc private model repo trên Hugging Face Hub). GitHub Actions chỉ lưu thông tin xác thực trong **GitHub Secrets** và tải model về khi build/test, hoặc chỉ truyền `MODEL_URI` để backend tự tải khi khởi động container.

**Ví dụ tải từ Hugging Face Hub trong GitHub Actions:**

```yaml
      - name: Download model from Hugging Face Hub
        env:
          HF_TOKEN: ${{ secrets.HF_TOKEN }}
        run: |
          pip install -q huggingface_hub
          python -c "
          from huggingface_hub import hf_hub_download
          hf_hub_download(
              repo_id='your-org/physiotherapy-mtl-model',
              filename='best_model.pt',
              revision='v13',
              local_dir='artifacts/production'
          )
          "
```

**Ưu điểm:**
- Tách rời hoàn toàn vòng đời phát triển model (ML) và vòng đời phát triển ứng dụng (Backend/CI/CD).
- Dễ nâng cấp lên mô hình nặng hơn (hàng trăm MB – nhiều GB) mà không lo giới hạn của GitHub.
- Phù hợp nếu hệ thống deploy sẵn trên AWS/GCP/Cloudflare.

**Nhược điểm:**
- Tốn công cấu hình ban đầu (tạo tài khoản, phân quyền IAM/token, quản lý secrets và rotation).

---

### Phương án 3: Commit duy nhất 1 file model production vào repo *(Nhanh nhất cho model nhỏ)*

**Ý tưởng:** Vẫn giữ `artifacts/` trong `.gitignore` để bỏ qua toàn bộ các thư mục train thử nghiệm (`Model v7..v13`), nhưng cho phép Git theo dõi **duy nhất 1 file model chính thức** ở một đường dẫn cố định.

**Ví dụ cấu hình `.gitignore`:**

```gitignore
# Bỏ qua toàn bộ artifacts thử nghiệm local
artifacts/*
# Chỉ cho phép theo dõi thư mục/file production chính thức
!artifacts/production/
!artifacts/production/best_model.pt
```

**Ưu điểm:**
- Không cần thêm bước tải file trong GitHub Actions; `actions/checkout` sẽ có sẵn file model để chạy unit test và đóng gói Docker image ngay.
- Với kích thước hiện tại (~230 KB), việc lưu 1 file vào Git không gây ảnh hưởng đáng kể tới tốc độ clone.

**Nhược điểm:**
- Không phù hợp nếu tần suất cập nhật weights cao hoặc sau này chuyển sang kiến trúc nặng hơn (vài chục MB trở lên), vì Git sẽ lưu toàn bộ các phiên bản nhị phân cũ trong lịch sử commit.

---

## 4. Các lựa chọn nên tránh

1. **Không dùng GitHub Actions Artifacts (`actions/upload-artifact`):**
   - Đây chỉ là bộ nhớ tạm để truyền dữ liệu giữa các job trong cùng một workflow run và sẽ **tự động bị xóa sau tối đa 90 ngày**. Không dùng để lưu trữ model lâu dài.
2. **Tránh dùng Git LFS cho CI/CD trên gói GitHub Free:**
   - Gói miễn phí của GitHub LFS chỉ giới hạn **1 GB băng thông/tháng**. Khi chạy CI/CD thường xuyên, mỗi lần runner checkout sẽ tính vào băng thông và rất dễ chạm trần, làm gián đoạn pipeline.
3. **Không commit toàn bộ thư mục `artifacts/` lên Git:**
   - Các bản thử nghiệm cũ (`Model v7`, `Model v8`, ...) và log training không cần thiết cho môi trường production, dễ gây nhầm lẫn phiên bản và phình dung lượng repo.

---

## 5. Khuyến nghị chốt phương án cho nhóm

- **Lựa chọn cân bằng nhất (đề xuất mặc định):** Dùng **GitHub Releases** — sạch repo, chuẩn quy trình CI/CD, quản lý version rõ ràng và không tốn chi phí hay công cấu hình cloud ngoài.
- **Nếu ưu tiên tốc độ triển khai ngay lập tức** (tận dụng kích thước file ~230 KB): Dùng **Phương án 3** (track đúng 1 file `artifacts/production/best_model.pt`), sau này khi cần mở rộng thì chuyển sang GitHub Releases hoặc Object Storage.
- **Nếu hạ tầng deploy đã dùng sẵn AWS/GCP/Cloudflare** và muốn tách riêng hoàn toàn ML với Backend: Dùng **S3 / GCS / Cloudflare R2 / Hugging Face Hub**.
