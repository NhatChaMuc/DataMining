# Notebook sequence

Các notebook được tạo theo thứ tự sau:

1. `01_eda_and_sampling.ipynb`: đọc chunk, EDA thiếu dữ liệu, tách Test giữ tỷ lệ thật.
2. `02_feature_engineering.ipynb`: routing và thống kê theo trạm.
3. `03_anomaly_detection.ipynb`: Isolation Forest và LOF chỉ học trên Normal.
4. `04_supervised_and_ablation.ipynb`: Random Forest/LightGBM và thí nghiệm nhãn.
5. `05_error_and_path_analysis.ipynb`: phân tích lỗi và lộ trình nguy cơ cao.

Mọi phép chia và lấy mẫu phải dùng `random_state=42`.

