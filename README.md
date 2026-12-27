# DM26-12: Phát hiện Sản phẩm Lỗi trên Dây chuyền Sản xuất
*(Defect Detection in Production Lines: Unsupervised Anomaly Detection versus Supervised Classification)*

## 1. Giới thiệu bài toán & Bối cảnh nghiệp vụ

Trong sản xuất công nghiệp hiện đại, tỷ lệ sản phẩm lỗi trên dây chuyền thường rất thấp (khoảng **0,58%**), nhưng chi phí khi một sản phẩm lỗi lọt ra thị trường là rất lớn. Trên thực tế, các nhà máy thường có rất nhiều dữ liệu đo lường của sản phẩm đạt chuẩn nhưng lại **thiếu nhãn lỗi đầy đủ** (hoặc xuất hiện các kiểu lỗi mới chưa từng ghi nhận).

Dự án này giải quyết bài toán thực tiễn của kỹ sư chất lượng (QA/QC) thông qua việc đối chiếu hai hướng tiếp cận khai phá dữ liệu:
1. **Phát hiện bất thường (Unsupervised/Semi-supervised Anomaly Detection):** Chỉ học từ đặc trưng của **sản phẩm đạt (Normal)** để nhận diện các điểm sai lệch.
2. **Phân lớp có giám sát (Supervised Classification):** Học từ cả sản phẩm đạt và sản phẩm lỗi với các mức độ sẵn có nhãn khác nhau (10%, 25%, 50%, 100%).

* **Đầu vào:** Các chỉ số đo lường cảm biến ẩn danh và dấu vết lộ trình sản phẩm đi qua các trạm (`L{dây_chuyền}_S{trạm}_F{đặc_trưng}`).
* **Đầu ra:** Điểm bất thường hoặc xác suất lỗi của từng sản phẩm; các trường hợp rủi ro cao và thống kê liên hệ giữa lộ trình trạm với tỷ lệ lỗi.
* **Chỉ số đánh giá chính:**
  * Đánh giá theo ngân sách kiểm tra chất lượng thực tế (chỉ kiểm tra được **0,5%**, **1%**, hoặc **2%** sản phẩm): `Precision@k` và `Recall@k`.
  * Đánh giá tổng thể trên dữ liệu mất cân bằng cực mạnh: `PR-AUC` và `MCC` *(Không dùng Accuracy làm chỉ số chính do dự đoán toàn bộ "đạt" đã đạt 99,42%)*.

---

## 2. Phương pháp luận & Thuật toán sử dụng

### 2.1. Kỹ thuật tạo đặc trưng (Feature Engineering)
* **Khai thác mẫu giá trị thiếu (Routing Features):** Dữ liệu Bosch cực kỳ thưa do sản phẩm chỉ đi qua một số trạm nhất định. Thay vì chỉ điền khuyết mù quáng, hệ thống trích xuất ma trận nhị phân đánh dấu **lộ trình trạm** (`Station Path`) mà từng sản phẩm đi qua.
* **Thống kê theo trạm & Giảm chiều:** Loại bỏ các cột thiếu > 95%, tính các đặc trưng thống kê theo từng trạm (`Station`), và áp dụng `PCA` để giảm chiều dữ liệu cho các thuật toán dựa trên khoảng cách.

### 2.2. Nhóm Phát hiện bất thường (Chỉ học trên dữ liệu sản phẩm Đạt)
* **Isolation Forest:** Cô lập các sản phẩm sai lệch thông qua độ sâu trung bình trên tập các cây phân chia ngẫu nhiên. Hiệu quả cao với dữ liệu nhiều chiều.
* **Local Outlier Factor (LOF - `novelty=True`):** Đo lường độ lệch mật độ cục bộ của một sản phẩm so với các láng giềng gần nhất trong không gian đã giảm chiều PCA.

### 2.3. Nhóm Phân lớp có giám sát (Đối chiếu & Thí nghiệm lượng nhãn)
* **Random Forest / LightGBM (với `class_weight` / `scale_pos_weight`):** Huấn luyện trên cùng tập đặc trưng với các kịch bản **10%, 25%, 50%, và 100% nhãn lỗi** nhằm xác định ngưỡng số lượng nhãn tối thiểu để mô hình có giám sát vượt qua được phát hiện bất thường.

*(Tùy chọn mở rộng: Mạng Autoencoder nhỏ huấn luyện trên CPU hoặc khai phá luật kết hợp giữa lộ trình trạm và trạng thái lỗi).*

---

## 3. Dataset sử dụng

* **Tên dataset:** Bosch Production Line Performance
* **Nguồn tải:** [Kaggle - Bosch Production Line Performance](https://www.kaggle.com/c/bosch-production-line-performance/data)
* **Quy mô gốc:** ~1,18 triệu sản phẩm, 4 dây chuyền, 52 trạm, tỷ lệ lỗi ~0,58%.
* **File sử dụng:** `train_numeric.csv` (bắt buộc), `train_date.csv` (tùy chọn).
* **Lưu ý lưu trữ:** Không đưa các file dữ liệu gốc dung lượng lớn (`.csv`) lên Git. Vui lòng xem hướng dẫn tải trong thư mục `data/`.

---

## 4. Cấu trúc thư mục dự án

```text
DataMining/
├── README.md                   # Hướng dẫn cài đặt, cấu trúc và quy trình tái lập kết quả
├── requirements.txt            # Danh sách thư viện và phiên bản cố định
├── data/
│   ├── download_data.md        # Hướng dẫn tải dữ liệu
│   ├── raw/                    # CSV nguồn (không commit)
│   └── processed/              # Parquet đã chia tập, feature và prediction (không commit)
├── notebooks/                  # Các notebook thực nghiệm theo từng giai đoạn
│   ├── 01_eda_and_sampling.ipynb       # Đọc theo chunk, phân tích cấu trúc trạm, chia Test giữ tỷ lệ thật
│   ├── 02_feature_engineering.ipynb    # Lọc cột thiếu >95%, tạo đặc trưng lộ trình (Routing) & thống kê trạm
│   ├── 03_anomaly_detection.ipynb      # Huấn luyện Isolation Forest & LOF (chỉ trên dữ liệu Normal)
│   ├── 04_supervised_and_ablation.ipynb# Huấn luyện LightGBM/RF & thí nghiệm 10%-100% nhãn lỗi
│   └── 05_error_and_path_analysis.ipynb# Phân tích 20 ca bất thường điển hình & lộ trình nguy cơ cao
├── src/                        # Mã nguồn sạch, tái sử dụng (Modular Pipeline)
│   ├── data_loader.py          # Hàm đọc chunksize, ép kiểu float32 và lưu định dạng Parquet
│   ├── features.py             # Lọc cột thưa, routing và thống kê theo trạm
│   ├── models.py               # Đóng gói mô hình Anomaly Detection & Supervised Classifiers
│   └── metrics.py              # Tính Precision@k, Recall@k (0.5%, 1%, 2%), PR-AUC, MCC
├── results/                    # Lưu bảng kết quả (.csv) và biểu đồ (.png) phục vụ báo cáo
└── reports/                    # Báo cáo đồ án (PDF), slide thuyết trình và phụ lục
```

---

## 5. Hướng dẫn cài đặt & Chạy thực nghiệm

### Yêu cầu phần cứng & Tối ưu bộ nhớ
* **Cấu hình tối thiểu:** Laptop **8 GB RAM** (khuyến nghị 16 GB RAM), không bắt buộc GPU.
* **Chiến lược xử lý dữ liệu:**
  1. `train_numeric.csv` được đọc theo từng khối (`chunksize=100_000`); đặc trưng cảm biến được ép về `float32`.
  2. Chia Test phân tầng 20%, giữ tỷ lệ lỗi gần tỷ lệ gốc (~0,58%).
  3. Tập Train lấy toàn bộ sản phẩm lỗi còn lại và 10% sản phẩm đạt còn lại; các tập được lưu thành nhiều file Parquet để giới hạn bộ nhớ và tái sử dụng.
  4. File CSV, Parquet và kết quả sinh ra đã được ignore bởi Git; không push dữ liệu hoặc artifact dung lượng lớn.

### Bước 1: Clone repository và cài đặt thư viện

```bash
git clone https://github.com/NhatChaMuc/DataMining
cd DataMining
pip install -r requirements.txt
```

*Các thư viện được pin trong `requirements.txt`. Dự án đã được kiểm tra với Python 3.13; scikit-learn 1.7.2 và LightGBM 4.6.0 là các phiên bản tương thích.*

### Bước 2: Tải dữ liệu
1. Truy cập trang cuộc thi [Bosch Production Line Performance trên Kaggle](https://www.kaggle.com/c/bosch-production-line-performance/data) và chấp nhận điều khoản.
2. Tải `train_numeric.csv.zip`, giải nén file bên trong thành `data/raw/train_numeric.csv`.
3. `train_date.csv` hiện chưa được sử dụng trong pipeline notebook.

### Bước 3: Thứ tự chạy quy trình (Tái lập kết quả)
Chạy lần lượt các notebook trong thư mục `notebooks/` từ thư mục gốc repository. Có thể mở JupyterLab bằng:

```bash
jupyter lab
```

Mọi bước chia dữ liệu và lấy mẫu dùng `random_state=42`.

1. `01_eda_and_sampling.ipynb`: EDA theo chunk, báo cáo thiếu theo cột/trạm, trực quan hóa, chia Test phân tầng và lấy mẫu Train.
2. `02_feature_engineering.ipynb`: Fit bộ lọc cột trên Train, tạo routing và thống kê trạm, lưu `train_features.parquet` và `test_features.parquet`.
3. `03_anomaly_detection.ipynb`: Fit Isolation Forest và LOF chỉ trên Normal Train; dùng PCA cho các thí nghiệm tương ứng, đánh giá trên Test.
4. `04_supervised_and_ablation.ipynb`: So sánh Random Forest/LightGBM theo 10%, 25%, 50%, 100% nhãn lỗi và ablation nhóm đặc trưng.
5. `05_error_and_path_analysis.ipynb`: Xuất top-20 anomaly/supervised cases, xếp hạng trạm theo defect rate/lift và lưu biểu đồ phân tích.

Các kết quả tái lập được lưu trong `results/` và `data/processed/`. Notebook 05 dùng tỷ lệ lỗi theo trạm trên tập Test để phân tích liên hệ; đây là thống kê quan sát, không chứng minh quan hệ nhân quả.


## 6. Pipeline nâng cấp (thực nghiệm)

Xem [UPGRADE.md](UPGRADE.md) để chạy pipeline đa nguồn, ensemble và tối ưu ngưỡng theo mục tiêu tối thiểu Precision 55% / Recall 45%. Pipeline gốc vẫn được giữ nguyên. Mục tiêu này chưa được xác nhận trên bộ dữ liệu thật.
