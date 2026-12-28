# DM26-12 · Phát hiện sản phẩm lỗi trên dây chuyền Bosch

Dự án so sánh các phương pháp phát hiện bất thường và phân lớp có giám sát trên dữ liệu [Bosch Production Line Performance](https://www.kaggle.com/competitions/bosch-production-line-performance/data). Với tỷ lệ lỗi khoảng 0,58%, bài toán là phát hiện được nhiều lỗi trong giới hạn số sản phẩm mà bộ phận kiểm định có thể kiểm tra.

**`joint_s32` đạt Precision 24,28% và Recall 24,30% trên tập phát triển.** Mô hình phát hiện 1.337 trong 5.503 sản phẩm lỗi. Đây là kết quả dự đoán ngoài fold (OOF) trên 5 phần dữ liệu. `joint_s32` chưa được đánh giá trên Test.

[Thông số mô hình](results/balance/development/selection.json) · [Bảng 20 cấu hình](results/balance/development/candidates.csv) · [Phân tích lỗi theo lộ trình](results/balance/development/route_errors.csv)

## Chọn ngưỡng hay giới hạn số lượt kiểm tra?

Khi cần cân bằng hai chỉ số, dự án chọn ngưỡng tối đa hóa **min(Precision, Recall)**. Nếu nhiều ngưỡng cho cùng điểm, ưu tiên F1 cao hơn rồi số cảnh báo ít hơn. Khi số lượt kiểm tra đã cố định, hệ thống xếp điểm từ cao xuống thấp và chọn đúng `k` sản phẩm đầu tiên.

| Quy tắc áp dụng cho `joint_s32` trên 946.997 sản phẩm | Số kiểm tra | Bắt đúng | Báo nhầm | Bỏ sót | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Ngưỡng cân bằng ≈ 0,28501 | 5.506 | 1.337 | 4.169 | 4.166 | **24,28%** | **24,30%** |
| Top 0,5% | 4.734 | 1.288 | 3.446 | 4.215 | 27,21% | 23,41% |
| Top 1% | 9.469 | 1.490 | 7.979 | 4.013 | 15,74% | 27,08% |
| Top 2% | 18.939 | 1.683 | 17.256 | 3.820 | 8,89% | 30,58% |

Chuyển từ ngưỡng cân bằng sang kiểm tra 1% sản phẩm giúp bắt thêm 153 lỗi và cần thêm 3.963 lượt kiểm tra. Hai lộ trình qua S33–34–35–37 và S33–34–36–37 chiếm 3.738 trong 4.166 lỗi bị bỏ sót ở ngưỡng cân bằng.

## Mô hình và cách đánh giá

### Dữ liệu và kiểm soát rò rỉ

- Chia phân tầng theo `Response` với seed `2026`. Tập phát triển gồm 946.997 sản phẩm và 5.503 lỗi. Tập Test nội bộ gồm 236.750 sản phẩm và 1.376 lỗi. Cả hai được tách từ dữ liệu có nhãn của cuộc thi.
- Chia tập phát triển thành 5 fold. Mỗi sản phẩm nhận điểm từ mô hình được huấn luyện trên 4 fold còn lại. Chỉ lấy mẫu lại trong phần huấn luyện và giữ tỷ lệ lớp thực khi đánh giá.
- Dùng `Id` để ghép các bảng. Loại `Id`, `Response` và `fold` khỏi đầu vào dự đoán. Học bộ lọc cảm biến, chuẩn hóa và thống kê tham chiếu riêng trên phần huấn luyện của từng fold.
- Đặc trưng lịch sử chỉ dùng nhãn huấn luyện của sản phẩm hoàn tất trước thời điểm dự đoán. Điều này giả định kết quả kiểm định có ngay khi sản phẩm hoàn tất. Nếu nhãn thực tế về trễ, cần tính lịch sử theo thời điểm nhận nhãn.

### Các phương pháp

Isolation Forest, LOF và Autoencoder học từ sản phẩm đạt. Thí nghiệm với Random Forest và LightGBM sử dụng lần lượt 10%, 25%, 50% và 100% nhãn lỗi để đo [ảnh hưởng của lượng nhãn](results/target/label_ratio.csv).

`joint_s32` kết hợp ba điểm dự đoán với trọng số 50% cho XGBoost dùng đặc trưng dây chuyền, 25% cho CatBoost dùng lịch sử theo nhánh và 25% cho XGBoost dùng mức lệch cảm biến trong 12 và 240 bước thời gian gần nhất. Nhánh chuyên biệt S24 điều chỉnh điểm cho sản phẩm đủ dữ liệu tại S24, qua S33 và không qua S32. Với sản phẩm qua S32 nhưng thiếu S33, mô hình kết hợp thêm điểm từ hai bộ phân lớp riêng của nhóm này.

### Độ ổn định và giới hạn

Khi chọn ngưỡng trên bốn phần OOF rồi áp dụng cho phần còn lại, `joint_s32` đạt **Precision 24,26% và Recall 24,22%**. Về điểm cân bằng, mô hình vượt đối chứng nội bộ `paired180` ở 4/5 fold. Chênh lệch điểm cân bằng là +0,25 điểm phần trăm. [Khoảng 95%](results/balance/development/paired_intervals.csv) từ 5.000 lần lấy mẫu lại theo 581 khối thời gian trải từ −0,19 đến +0,51 điểm phần trăm. Khoảng này chứa 0 nên chưa thể khẳng định mức tăng sẽ lặp lại trên lô độc lập.

![Độ ổn định theo khối thời gian và số lỗi phát hiện theo từng lộ trình khi hai mô hình cùng kiểm tra 5.503 sản phẩm](results/balance/development/stability.png)

**Phạm vi của notebook 09.** [Cấu hình Test đã khóa](results/balance/advanced/protocol.json) dùng `paired180`. [Kết quả Test theo ngưỡng](results/balance/advanced/test_thresholds.csv) và [bảng theo ngân sách](results/balance/advanced/test_budgets.csv) thuộc lần đánh giá này. Tập Test đã được sử dụng trong quá trình phát triển. Cần một lô sản xuất độc lập để xác nhận hiệu năng của `joint_s32` trong tương lai.

## Cấu trúc dự án

```text
DataMining/
├── README.md
├── requirements.txt
├── data/
│   ├── download_data.md
│   ├── raw/                    CSV nguồn trên máy
│   └── processed/target/       Đặc trưng và dự đoán OOF trên máy
├── notebooks/                  10 notebook từ 00 đến 09
└── results/
    ├── target/                 Đối chứng, thí nghiệm tỷ lệ nhãn và luật kết hợp
    └── balance/                Thống kê lộ trình và sàng lọc cảm biến
        ├── development/        Lựa chọn và kiểm tra joint_s32 trên OOF
        └── advanced/           Cấu hình Test đã khóa và bảng đánh giá
```

GitHub lưu notebook, biểu đồ, bảng tổng hợp và cấu hình đánh giá. Dữ liệu gốc, bảng có mã sản phẩm, tệp Parquet trung gian và trọng số mô hình được tạo hoặc lưu trên máy.

## Cài đặt và chạy

Dùng Python 3.13. Các lệnh dưới đây dành cho PowerShell trên Windows.

```powershell
git clone https://github.com/NhatChaMuc/DataMining.git
Set-Location DataMining
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

**Xem kết quả có sẵn.** Mở [notebook 06](notebooks/06_tuning_and_ensemble.ipynb) và [notebook 08](notebooks/08_error_analysis.ipynb) để xem bảng OOF và phân tích lỗi đã lưu. Có thể chạy toàn bộ [notebook 09](notebooks/09_final_evaluation.ipynb) ngay sau khi cài đặt. Khi có [tệp kết quả đã khóa](results/balance/advanced/evaluation_locked.json), notebook kiểm tra cấu hình và hiển thị số liệu từ tệp này.

**Huấn luyện từ đầu.** Để giữ riêng kết quả đã tải về, mở PowerShell tại thư mục gốc của bản clone. Dùng một thư mục chạy mới, chưa có dữ liệu trung gian hoặc kết quả.

```powershell
New-Item -ItemType Directory -Path ..\DataMining-run\data\raw
Copy-Item -LiteralPath .\notebooks -Destination ..\DataMining-run -Recurse
.\.venv\Scripts\python.exe -m jupyterlab --ServerApp.root_dir=..\DataMining-run
```

Tải và giải nén `train_numeric.csv`, `train_date.csv` và `train_categorical.csv` vào `DataMining-run/data/raw/` theo [hướng dẫn dữ liệu](data/download_data.md). Chạy lần lượt **01 → 09** trong thư mục mới. Mỗi notebook tự gọi 00. Sau 03, chạy lại 01 để xem thống kê lộ trình trên toàn bộ tập phát triển. Notebook 06 huấn luyện và chọn ứng viên OOF, notebook 08 kiểm tra độ ổn định, notebook 09 đánh giá theo cấu hình Test riêng.

## Nội dung từng notebook

| Notebook | Công việc |
|---|---|
| [00 · Cấu hình](notebooks/00_setup.ipynb) | Đường dẫn, chia tập, chỉ số và kiểm tra ranh giới thời gian |
| [01 · Khám phá dữ liệu](notebooks/01_eda.ipynb) | Tỷ lệ thiếu, phân phối cảm biến và tỷ trọng lỗi theo lộ trình |
| [02 · Tiền xử lý](notebooks/02_split_and_preprocessing.ipynb) | Đọc theo khối, che nhãn Test và lọc cảm biến thiếu trên 95% theo fold |
| [03 · Tạo đặc trưng](notebooks/03_feature_engineering.ipynb) | Số đo, mã kiểm tra, lộ trình, thời gian và [đóng góp của từng nhóm](results/target/ablation.csv) |
| [04 · Phát hiện bất thường](notebooks/04_anomaly_detection.ipynb) | Isolation Forest, LOF, Autoencoder, kNN và khoảng cách Mahalanobis |
| [05 · Phân lớp](notebooks/05_supervised_and_label_ratio.ipynb) | Random Forest, LightGBM và mô hình chuyên biệt S24 |
| [06 · Chọn mô hình](notebooks/06_tuning_and_ensemble.ipynb) | Kết hợp mô hình, chọn ngưỡng, [đối chiếu trọng số](results/balance/development/model_checks.csv) và [kiểm tra theo fold](results/balance/development/folds.csv) |
| [07 · Luật kết hợp](notebooks/07_route_defect_rules.ipynb) | [Tần suất lộ trình](results/target/routes.csv) và [luật FP-Growth](results/target/rules.csv) |
| [08 · Phân tích lỗi](notebooks/08_error_analysis.ipynb) | [20 ngoại lệ](results/balance/advanced/anomaly20_summary.csv), báo nhầm, bỏ sót và so sánh ghép cặp |
| [09 · Đánh giá Test](notebooks/09_final_evaluation.ipynb) | Kiểm tra cấu hình, Precision@k, Recall@k, PR-AUC, Average Precision và MCC |
