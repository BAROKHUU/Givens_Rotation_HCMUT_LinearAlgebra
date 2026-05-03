# 🎯 Givens Rotation Image Processing App

Ứng dụng Python sử dụng **Givens Rotation** để:

* 🔄 Xoay ảnh (2D & 3D)
* 🗜️ Nén ảnh bằng QR Decomposition
* 🧹 Khử nhiễu ảnh
* 📊 Trực quan hóa kết quả bằng biểu đồ

---

## 📸 Demo Features

* Xoay ảnh theo:

  * 2D (trục Z)
  * 3D (trục X, Y, Z)
* Nén ảnh bằng QR (Givens Rotation)
* Khử nhiễu ảnh bằng ngưỡng thống kê
* Hiển thị:

  * Ảnh gốc / Input / Output
  * Ma trận và thông tin kích thước
  * Biểu đồ phân tích (PSNR, histogram, error map)

---

## ⚙️ Cài đặt

### 1. Clone repo

```bash
git clone https://github.com/BAROKHUU/Givens_Rotation_HCMUT_LinearAlgebra
cd givens-image-app
```

### 2. Cài thư viện

```bash
pip install -r requirements.txt
```

📄 File requirements: 

---

## ▶️ Cách chạy chương trình

```bash
python givens_rotation.py
```

📄 File chính: 

---

## 🖥️ Giao diện chính

Ứng dụng gồm 4 phần:

### 1. Load ảnh

* Chọn ảnh từ máy

### 2. Xoay ảnh (Givens Rotation)

* Chế độ 2D hoặc 3D
* Nhập góc xoay theo trục X, Y, Z

### 3. Xử lý nâng cao

* **Nén ảnh** (% giữ lại)
* **Khử nhiễu** (threshold)

### 4. Xuất ảnh

* Lưu ảnh sau khi xử lý

---

## 📊 Thuật toán chính

### 🔹 Givens Rotation

* Dùng để xoay ma trận và triệt tiêu phần tử
* Áp dụng trong QR Decomposition

### 🔹 QR Decomposition

* Phân rã:

  ```
  A = Q × R
  ```
* Dùng để:

  * Nén (làm sparse ma trận R)
  * Khử nhiễu

### 🔹 Xử lý block 8x8

* Chia ảnh thành các block nhỏ
* Xử lý từng block → tối ưu hiệu năng

---

## 📦 Công nghệ sử dụng

* Python 3.x
* NumPy
* Pillow (PIL)
* Matplotlib
* Numba
* Tkinter

---

## 🚀 Ý tưởng mở rộng

* Thêm GPU acceleration (CUDA)
* Xuất video demo
* So sánh với SVD / DCT
* Web version (Streamlit)

---
