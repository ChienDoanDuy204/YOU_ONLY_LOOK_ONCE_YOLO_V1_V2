# YOU_ONLY_LOOK_ONCE_YOLO_V1_V2
***This Repository is used to learning the artchitecture and the component of YOLO model. How to design the artchitecture of YOLOv2***

### Tech Stack & Packages

**Deep Learning & Computer Vision**

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![TorchVision](https://img.shields.io/badge/TorchVision-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![timm](https://img.shields.io/badge/timm-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Albumentations](https://img.shields.io/badge/Albumentations-FF6F00?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pillow](https://img.shields.io/badge/Pillow-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TorchMetrics](https://img.shields.io/badge/TorchMetrics-792EE5?style=for-the-badge&logo=pytorchlightning&logoColor=white)

**Backend & API**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Uvicorn](https://img.shields.io/badge/Uvicorn-2C3E50?style=for-the-badge&logo=gunicorn&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?style=for-the-badge&logo=pydantic&logoColor=white)
![WebSockets](https://img.shields.io/badge/WebSockets-010101?style=for-the-badge&logo=socketdotio&logoColor=white)

**Frontend**

![Next.js](https://img.shields.io/badge/Next.js-000000?style=for-the-badge&logo=nextdotjs&logoColor=white)
![React](https://img.shields.io/badge/React-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white)

## 📖 Project Overview (Tổng quan dự án)

Repository này được triển khai nhằm mục đích nắm bắt các thành phần và kiến trúc cốt lõi của mô hình YOLO v2 ***One model Object Detection in YOLO family***. Sau đó tiến hành triển khai và tối ưu các thành phần của mô hình để đạt được hiệu quả tốt nhất. Cuối cùng tiến hành đánh giá và so sánh với kết quả của bài báo gốc để đưa ra đánh giá toàn diện. Cuối cùng tiến hành triển khai nền tảng website application.

### Các thành phần, kỹ thuật cốt lõi (Core components) ###
- ***DarkNet***: Sử dụng dụng mô hình ResNet18 pretrained model như một backbone/ feature extractor để trích xuất đặc trưng của ảnh.
- ***Passthrough Layer***: Bổ sung đặc trưng ở độ phân giải cao (High Resolution) cho đặc trưng ở độ phân giải thấp từ đó giúp mô hình có thể phát hiện các vật thể nhỏ 
- ***Batch Normalization***: Các lớp Batch Normalization được áp dụng  sau các Convolutional Layer và trước hàm kích hoạt Leaky ReLU để tăng cường sự ổn định và tốc độ hội tụ của mô hình.
- ***Using Anchor Boxes***: Sử dụng anchor boxes - các hộp giới hạn giả định từ đó giúp cho mô hình có thể dự đoán và tinh chỉnh box một cách có hiệu quả hơn so với YOLO v1 dựa vào việc dự đoán sai lệch anchor box ban đầu so với Grough Trusth thay vì dự đoán vị trị tuyệt đối của bounding box.
- ***Dimension Clusters***: Sử dụng kỹ thuật phân cụm để tìm ra các anchor boxes có kích thước và tỉ lệ phổ biến nhất trong tập dữ liệu từ đó giúp cho việc tối ưu anchor box trở nên dễ dàng hơn.
- ***Using fully convolutional layers***: Sử dụng fully convolutional layers - các lớp fully convolution giúp cho mô hình có thể thích nghi với mọi kích thước ảnh đầu vào.
- ***Multi-Scale Training***: Huấn luyện mô hình với đa tỷ lệ kích thước ảnh đầu vào cứ sau 10 batch chọn một kích thước ảnh ngẫu nhiên trong tập kích thước có bội số là 32 {320, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640}.
- ***Using Data Augumentation***: Sử dụng các kỹ thuật tăng cường DL giúp tăng tổng quát hóa của mô hình.
- ***Training for Detection***: Sử dụng liên tiếp 3 lớp Convolution layer với 1024 filter. Cuối cùng sử dụng 1 lớp Convoltion layer để dự đoán đầu ra của mô hình với shape (B, 13,13,125) trong đó (5 boxes dự đoán tại mỗi grid cell của feature maps với 4 tọa độ, 1 confidence score - độ tin cậy của bounding box đó và 20 class probabilities - xác suất của mỗi lớp ứng với 20 lớp trong tập dữ liệu của mỗi box).

---

## Cấu trúc thư mục chính (Project Structure)

```text
YOU_ONLY_LOOK_ONCE_YOLO_V1_V2/
├── backend/                # FastAPI server cho API & WebSocket inference
├── frontend/               # Next.js web application
├── model/                  # Kiến trúc YOLOv2 & K-Means anchor clustering
├── notebooks/              # Các notebook thống kê dữ liệu, huấn luyện và kiểm thử
├── src/data/               # Script tải và tổ chức dữ liệu Pascal VOC
├── config.json             # Cấu hình mô hình, anchors, classes và tham số mặc định
├── model_weight.pth        # Trọng số mô hình đã huấn luyện
├── requirements.txt        # Danh sách các thư viện Python cần thiết
└── start.sh                # Script khởi chạy đồng thời Backend và Frontend
```

## Cài đặt Repository (Clone Repository)

Clone repository về máy và di chuyển vào thư mục gốc của dự án:

```bash
git clone https://github.com/ChienDoanDuy204/YOU_ONLY_LOOK_ONCE_YOLO_V1_V2.git
cd YOU_ONLY_LOOK_ONCE_YOLO_V1_V2
```

## Cài đặt môi trường (Environment Setup)

Bạn có thể chọn **Conda** hoặc **Python `venv`** để tạo môi trường độc lập cho dự án.

### Cách 1: Sử dụng Conda (Khuyến nghị)

```bash
conda create -n venv python=3.11 -y
conda activate venv
```

### Cách 2: Sử dụng Python `venv`

```bash
python3 -m venv .venv
# Trên Linux / macOS
source .venv/bin/activate
# Hoặc trên Windows:
.venv\Scripts\activate
```

## Cài đặt các thư viện cần thiết (Install Dependencies)

### 1. Cài đặt thư viện Python

Sau khi đã kích hoạt môi trường (`venv` hoặc `.venv`), cài đặt toàn bộ các package trong `requirements.txt`:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Cài đặt thư viện cho Frontend (Node.js)

Nếu chạy ứng dụng web, bạn cần cài đặt Node.js / `npm` và các package của Next.js trong thư mục `frontend/`:

```bash
cd frontend
npm install
cd ..
```

## Hướng dẫn chạy dự án (Running the Project)

### 1. Chạy ứng dụng Web (Backend FastAPI + Frontend Next.js)

#### Cách nhanh (Linux / macOS) với `start.sh`

```bash
chmod +x start.sh
./start.sh
```

Nếu muốn chỉ định rõ đường dẫn Python của môi trường đang kích hoạt (ví dụ Conda `venv`), chạy:

```bash
PYTHON_BIN=$(which python) ./start.sh
```

Sau khi khởi chạy thành công:
- **Frontend UI**: `http://localhost:3000`
- **Backend API**: `http://localhost:8000` (Swagger Docs: `http://localhost:8000/docs`)

#### Chạy thủ công từng thành phần

Mở 2 terminal riêng biệt:

- **Terminal 1 — Khởi chạy Backend (FastAPI):**
  ```bash
  uvicorn backend.main:app --host 0.0.0.0 --port 8000
  ```

- **Terminal 2 — Khởi chạy Frontend (Next.js):**
  ```bash
  cd frontend
  NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev -- --port 3000
  ```

### 2. Tải dữ liệu Pascal VOC

Để tải bộ dữ liệu Pascal VOC 2007 & 2012 vào thư mục `data/`, chạy lệnh sau từ thư mục gốc:

```bash
python src/data/download_data.py
```

## Kết quả đánh giá mô hình (Model Evaluation Results)

Mô hình YOLOv2 (backbone ResNet18) được huấn luyện trong 160 epochs (Multi-Scale Training, khôi phục trọng số tốt nhất tại **Epoch 140**) và đánh giá tại độ phân giải `416x416` bằng `torchmetrics` (`MeanAveragePrecision`):

| Tập dữ liệu (Split) | Độ phân giải (Input Size) | mAP@50 (VOC) | mAP@75 | mAP@[0.50:0.95] |
| :--- | :---: | :---: | :---: | :---: |
| **Training Set** | `416 x 416` | **78.09%** (`0.7809`) | 35.63% (`0.3563`) | 39.57% (`0.3957`) |
| **Validation Set** | `416 x 416` | **60.34%** (`0.6034`) | 25.11% (`0.2511`) | 29.07% (`0.2907`) |

### 🖼️ Giao Diện Hệ Thống (System Interfaces Preview)

#### 1. Trang chủ (Landing Page)
![Landing Page](.github/assets/LandingPage.png)

#### 2. Không gian làm việc chính (Main Workspace)
![Main Workspace](.github/assets/MainWorkSpace.png)

#### 3. Kết quả nhận diện (Detection Result)
![Detection Result](.github/assets/Result.png)
