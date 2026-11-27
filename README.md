# Phase 3: Nghiên cứu về Mạng Neural trong Nhận dạng Ảnh

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![HuggingFace](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow.svg)
![Platform](https://img.shields.io/badge/Platform-Google%20Colab%20(T4%20GPU)-orange.svg)

Kho lưu trữ mã nguồn và kết quả thực nghiệm **Tháng 3 (Phase 3)** trong khuôn khổ chương trình thực tập chuyên ngành Thị giác máy tính (Computer Vision) tại **Công ty Cổ phần Videa EdTech**.

---

## 1. Thông tin chung

| Hạng mục | Nội dung chi tiết |
| :--- | :--- |
| **Sinh viên thực hiện** | Nguyễn Mạnh Dũng (Khoa CNTT – Trường Đại học Mở Hà Nội) |
| **Đơn vị thực tập** | Công ty Cổ phần Videa EdTech |
| **Giai đoạn** | Tháng thứ 3 – Phase 3 (Nghiên cứu Mạng Neural trong nhận dạng ảnh) |
| **Công cụ & Hạ tầng** | Python, PyTorch, Torchvision, Hugging Face Transformers, Matplotlib, Google Colab (NVIDIA T4 GPU) |
| **Bộ dữ liệu** | CIFAR-10 (10 lớp, 60.000 ảnh) & CIFAR-100 (100 lớp, 60.000 ảnh) |

---

## 2. Cấu trúc kho lưu trữ

```text
├── Phase3_CIFAR10_CIFAR100.ipynb   # Notebook thực nghiệm đầy đủ (code, log huấn luyện, biểu đồ & ảnh dự đoán mẫu)
└── README.md                       # Tài liệu tổng quan dự án, tóm tắt lý thuyết và kết quả thực nghiệm
```

---

## 3. Nội dung nghiên cứu & Thực nghiệm

### 3.1. Cài đặt mạng CNN cơ bản trên tập dữ liệu CIFAR-10
* **Dữ liệu & Tiền xử lý:** 50.000 ảnh huấn luyện và 10.000 ảnh kiểm thử (kích thước `32 × 32` RGB, 10 lớp đối tượng). Áp dụng Data Augmentation gồm `RandomHorizontalFlip` và `RandomCrop(32, padding=4)` kết hợp chuẩn hóa tensor.
* **Kiến trúc `BasicCNN`:** Tự xây dựng từ đầu gồm 03 khối tích chập (`3 → 32 → 64 → 128` kênh, kernel `3 × 3`, `BatchNorm2d`, `ReLU`, `MaxPool2d 2 × 2`) nối tiếp với khối phân loại tuyến tính (`Linear` + `Dropout(p = 0.5)`).
* **Cấu hình huấn luyện:** 10 epochs, Batch Size = `128`, hàm mất mát `CrossEntropyLoss`, bộ tối ưu `Adam` (`lr = 0.001`).
* **Kết quả:** Training Loss giảm đều từ `1.5866` xuống **`0.8449`**; độ chính xác trên tập kiểm thử đạt **`75.41%`** ở Epoch 10, kèm trực quan hóa lưới 8 ảnh dự đoán mẫu trên tập Test.

### 3.2. Nghiên cứu kiến trúc học sâu hiện đại & Fine-tuning ViT trên CIFAR-100
* **Nghiên cứu lý thuyết 05 kiến trúc tiêu biểu:** Tổng hợp nguyên lý, ưu/nhược điểm và phạm vi ứng dụng của **CNN**, **Transformer**, **ViT (Vision Transformer)**, **GAN** và **FPN (Feature Pyramid Network)**.
* **Lựa chọn mô hình:** Sử dụng kiến trúc **Vision Transformer (ViT)** kết hợp kỹ thuật Học chuyển giao (Transfer Learning) từ trọng số tiền huấn luyện `google/vit-base-patch16-224-in21k` trên Hugging Face, tùy biến đầu ra thành 100 lớp cho tập CIFAR-100.
* **Cấu hình tối ưu hóa:** Phóng to ảnh đầu vào lên `224 × 224` (patch `16 × 16`), fine-tune trong 03 epochs với Batch Size = `64`, bộ tối ưu `AdamW` (`lr = 5e-5`, `weight_decay = 0.01`) kết hợp tính toán chính xác hỗn hợp tự động (`torch.amp.autocast` + `GradScaler`).
* **Kết quả:** Hội tụ nhanh sau 03 epochs với Test Accuracy tăng lần lượt qua từng epoch: `89.18%` (Loss `2.1648`) → `90.19%` (Loss `0.4011`) → **`91.19%`** (Avg Loss = **`0.1690`**), kèm lưới 8 ảnh dự đoán mẫu trên tập Test CIFAR-100.

---

## 4. Bảng tổng hợp và so sánh kết quả thực nghiệm

| Tiêu chí so sánh | Phần 3.1: BasicCNN (Tự xây dựng) | Phần 3.2: Pre-trained ViT (Fine-tune) |
| :--- | :--- | :--- |
| **Bộ dữ liệu** | CIFAR-10 (10 lớp) | CIFAR-100 (100 lớp) |
| **Kích thước ảnh đầu vào** | 32 × 32 pixel | 224 × 224 pixel (Patch 16 × 16) |
| **Phương pháp huấn luyện** | Huấn luyện từ đầu (From scratch) | Transfer Learning (`google/vit-base-patch16-224-in21k`) |
| **Batch Size & Optimizer** | Batch 128 \| Adam (`lr = 0.001`) | Batch 64 \| AdamW (`lr = 5e-5`, `wd = 0.01`) + AMP |
| **Số Epoch huấn luyện** | 10 epochs | 3 epochs |
| **Training Loss cuối cùng** | **0.8449** | **0.1690** |
| **Test Accuracy cao nhất** | **75.41%** | **91.19%** |

**Đánh giá chung:** Dù bộ dữ liệu CIFAR-100 có số lượng nhãn gấp 10 lần CIFAR-10 (100 lớp so với 10 lớp), mô hình **Pre-trained ViT** vẫn đạt độ chính xác cao hơn **`+15.78%`** (`91.19%` so với `75.41%`) chỉ sau 3 epochs, khẳng định hiệu quả vượt trội của cơ chế Self-Attention kết hợp trọng số tiền huấn luyện quy mô lớn.

---

## 5. Hướng dẫn chạy lại thực nghiệm

1. Mở tệp `Phase3_CIFAR10_CIFAR100.ipynb` trên **Google Colab**.
2. Chọn **Thời gian chạy (Runtime) → Thay đổi loại thời gian chạy (Change runtime type) → T4 GPU**.
3. Chạy tuần tự từng ô mã từ trên xuống dưới để tái tạo quá trình huấn luyện, log đánh giá, biểu đồ trực quan hóa và ảnh dự đoán mẫu.
