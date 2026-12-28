# DM26-12 · Phát hiện sản phẩm lỗi trên dây chuyền Bosch

Dự án dùng số đo cảm biến, mã kiểm tra và thời điểm đi qua từng trạm để xếp hạng sản phẩm có nguy cơ lỗi (`Response = 1`). Dữ liệu đến từ [Bosch Production Line Performance](https://www.kaggle.com/competitions/bosch-production-line-performance/data). Trong 946.997 sản phẩm thuộc tập phát triển, chỉ 5.503 sản phẩm có lỗi (0,58%).

## Kết quả trên 5 fold phân tầng

**Mức cân bằng cao nhất đạt 26,97% khi có dữ liệu của cả lô.** Nếu chỉ tra sản phẩm lân cận trong tập huấn luyện, mức cân bằng đạt **26,47%**. Cả hai cấu hình đều chưa đạt mục tiêu Precision và Recall cùng từ 60% trở lên.

| Cấu hình | Ngưỡng ≈ | Precision | Recall | F1 | AP | min(P, R) |
|---|---:|---:|---:|---:|---:|---:|
| [`extended`](results/balance/neighbors/best_ref.json) | 0.09643147 | 26,47% | 26,48% | 26,47% | 21,14% | **26,47%** |
| [`mean_lot`](results/balance/neighbors/best_lot.json) | 0.09740813 | 27,01% | 26,97% | 26,99% | 22,30% | **26,97%** |

- **`extended`** dùng LightGBM để so sánh sản phẩm với các sản phẩm lân cận trong bốn fold huấn luyện. Mô hình phát hiện **1.457 lỗi** sau 5.505 lượt kiểm tra, báo nhầm 4.048 và bỏ sót 4.046.
- **`mean_lot`** lấy trung bình điểm của `extended` và `lot`. Nhánh `lot` dùng cả đầu vào chưa gắn nhãn của các sản phẩm khác trong fold đánh giá để xác định thứ tự. Cấu hình này phát hiện **1.484 lỗi** sau 5.495 lượt kiểm tra, báo nhầm 4.011 và bỏ sót 4.019.

Đây là **dự đoán ngoài fold (OOF)**. Mỗi sản phẩm được chấm bởi mô hình học từ bốn fold còn lại. Việc chọn cấu hình và ngưỡng trên cùng bộ dự đoán có thể khiến kết quả lạc quan. Cả hai cấu hình có thể cần dữ liệu của sản phẩm đứng sau, nên cần đánh giá riêng trước khi dùng theo thời gian thực. AP là Average Precision trên toàn bộ thứ hạng. Các ngưỡng trong bảng đã làm tròn. Khi chạy lại, dùng giá trị đầy đủ trong tệp JSON của từng cấu hình.

[8 cấu hình](results/balance/neighbors/scores.csv) · [20 lượt huấn luyện](results/balance/neighbors/training.csv) · [Chỉ số theo số lượt kiểm tra](results/balance/neighbors/budgets.csv) · [Phân tích lỗi](notebooks/08_error_analysis.ipynb)

![Đường Precision–Recall và độ ổn định của ngưỡng giữa các fold](results/balance/neighbors/comparison.png)

## Chọn ngưỡng và số lượt kiểm tra

Khi cần cân bằng hai chỉ số, chọn ngưỡng tối đa hóa **min(Precision, Recall)**, giữ cả nhóm đồng điểm. Nếu nhiều ngưỡng cùng đạt mức cao nhất, ưu tiên F1 cao hơn rồi số cảnh báo ít hơn. Khi có giới hạn số lượt kiểm tra, xếp điểm từ cao xuống thấp và lấy đúng `k` sản phẩm đầu tiên.

| Quy tắc với `extended` | Kiểm tra | Phát hiện đúng | Báo nhầm | Bỏ sót | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Ngưỡng cân bằng | 5.505 | 1.457 | 4.048 | 4.046 | 26,47% | 26,48% |
| Top 0,5% | 4.734 | 1.382 | 3.352 | 4.121 | 29,19% | 25,11% |
| Cố định 5.503 lượt | 5.503 | 1.456 | 4.047 | 4.047 | 26,46% | 26,46% |
| Top 1% | 9.469 | 1.733 | 7.736 | 3.770 | 18,30% | 31,49% |
| Top 2% | 18.939 | 2.159 | 16.780 | 3.344 | 11,40% | 39,23% |

Kiểm tra 1% sản phẩm thay cho ngưỡng cân bằng giúp phát hiện thêm **276 lỗi** và cần thêm **3.964 lượt kiểm tra**. Nếu yêu cầu Recall đạt ít nhất 60%, Precision tốt nhất của `extended` là 2,19%. Với Precision từ 60%, Recall tốt nhất là 14,36%.

Ở cùng mức 5.503 lượt kiểm tra, cần bắt đúng ít nhất **3.302 lỗi** để cả hai chỉ số đạt 60%. Khi đó `extended` còn thiếu 1.846 lỗi và `mean_lot` còn thiếu 1.818 lỗi. Mức 5.503 được dùng để so sánh các cấu hình vì bằng số lỗi đã biết trong tập phát triển.

## EDA và tiền xử lý

**Thứ tự sản phẩm.** Khi sắp theo `Id`, có 27.103 sản phẩm bắt đầu cùng thời điểm với sản phẩm kế tiếp. Trong nhóm này có 1.900 lỗi (7,01%), cao hơn tỷ lệ chung 0,58%. Mối liên hệ này có thể phụ thuộc cách xuất dữ liệu. Các chu kỳ 240 và 1.680 bước dùng để thăm dò hiệu ứng ngày và tuần chỉ là giả định.

**Sản phẩm trùng nhau.** Trong [647 cặp có cùng số đo và mã nhưng khác nhãn](results/balance/neighbors/pairs.csv), sản phẩm đứng trước mang nhãn lỗi ở 613 cặp. Thông tin về mâu thuẫn nhãn chỉ phục vụ EDA. Khi dự đoán, mô hình có thể dùng số sản phẩm trùng mà không cần biết nhãn của chúng.

[Thời gian và số trạm](results/balance/neighbors/timing.png) · [Khoảng cách theo Id và thời gian](results/balance/neighbors/distances.png) · [Trùng lặp và lộ trình](results/balance/neighbors/patterns.png) · [Tỷ lệ lỗi theo nhóm](results/balance/neighbors/factors.csv)

1. Đọc ba bảng theo khối, đối chiếu `Id` và tạo chữ ký riêng cho số đo và mã để nhận diện nhóm trùng. Loại `Id` gốc, chữ ký, `fold` và `Response` khỏi đầu vào mô hình.
2. Sắp theo `Id`, thời điểm bắt đầu, thời điểm hoàn tất và thời gian trong từng lộ trình. Tính chênh lệch với sản phẩm trước và sau, loại chính dòng đang xét.
3. [Chọn biến trong từng fold huấn luyện](results/balance/neighbors/selection_by_fold.csv). Loại cảm biến thiếu trên 95%. Giữ biến có ít nhất một nhóm từ 200 mẫu, tỷ lệ lỗi chênh tối thiểu 1,35 lần theo một trong hai chiều so với mức nền và độ lệch chuẩn hóa tuyệt đối từ 3.
4. Chọn tối đa 100 cảm biến và 60 trường thời gian, số đếm hoặc lộ trình trước khi bổ sung đặc trưng lân cận. Dùng `float32`, giữ `NaN` cho LightGBM và giữ nguyên tỷ lệ lớp trong cả năm fold. Không dùng SMOTE hoặc thay đổi trọng số lớp trong thí nghiệm này.

## Đóng góp của đặc trưng lân cận

Ba cột tỷ lệ được tính tại ngưỡng cân bằng riêng của từng cấu hình. Cột cuối dùng chung giới hạn 5.503 lượt kiểm tra.

| Cấu hình | Đặc trưng hoặc cách kết hợp | Precision | Recall | min(P, R) | Phát hiện đúng ở 5.503 lượt |
|---|---|---:|---:|---:|---:|
| `base` | Không dùng sản phẩm lân cận | 20,81% | 20,66% | 20,66% | 1.137 |
| `ref` | Tra trong bốn fold huấn luyện | 24,52% | 24,53% | 24,52% | 1.349 |
| `extended` | Thêm so sánh cặp và lịch sử kiểm định | 26,47% | 26,48% | 26,47% | 1.456 |
| `mean_ref` | Trung bình cộng của `ref` và `extended` | 26,15% | 26,08% | 26,08% | 1.435 |
| `geom_ref` | Trung bình nhân của `ref` và `extended` | 25,85% | 25,88% | 25,85% | 1.422 |
| `lot` | Tra trên toàn lô | 25,45% | 25,48% | 25,45% | 1.400 |
| `mean_lot` | Trung bình cộng của `lot` và `extended` | 27,01% | 26,97% | 26,97% | 1.484 |
| `geom_lot` | Trung bình nhân của `lot` và `extended` | 26,45% | 26,39% | 26,39% | 1.452 |

Với 5.503 lượt kiểm tra, `extended` phát hiện thêm **319 lỗi** so với `base`. [Khoảng 95% theo khối thời gian](results/balance/neighbors/uncertainty.csv) là +243 đến +405 lỗi khi giữ nguyên danh sách cảnh báo. [Bảng đối chiếu](results/balance/neighbors/recovery.csv) cho biết số lỗi bắt thêm và mất đi ở từng nhóm.

## Kiểm tra độ ổn định và giới hạn

- **Chuyển ngưỡng giữa các fold.** Khi chọn ngưỡng trên bốn phần OOF rồi áp dụng cho phần còn lại, mức cân bằng gộp là 26,46% với `extended` và 26,95% với `mean_lot`. Xem [40 lần áp dụng ngưỡng](results/balance/neighbors/threshold_transfer.csv).
- **Thời điểm nhận nhãn.** Đặc trưng lịch sử chỉ dùng nhãn huấn luyện của sản phẩm hoàn tất trước dòng hiện tại. Nếu kết quả kiểm định về trễ, cần tính lịch sử theo thời điểm nhận nhãn thực tế.
- **Tập Test nội bộ.** Dữ liệu có nhãn được chia phân tầng theo `Response` với seed `2026`. Phần giữ lại gồm 236.750 sản phẩm và 1.376 lỗi. [Notebook 09](notebooks/09_final_evaluation.ipynb) dùng [cấu hình đã khóa](results/balance/advanced/protocol.json) của `paired180`. Hai cấu hình trong bảng đầu chưa được đánh giá trên Test. Tập Test nội bộ đã được dùng trong quá trình phát triển nên cần một lô độc lập để xác nhận hiệu năng.

<details>
<summary>Các thí nghiệm đối chứng về tiền xử lý, phát hiện bất thường và mô hình theo trạm</summary>

Các thí nghiệm dưới đây có quy tắc lấy mẫu và chọn mô hình riêng.

| Nội dung | Kết quả và phương pháp |
|---|---|
| Tiền xử lý | [31 cấu hình](results/balance/preprocessing/ablation.csv), [giá trị thiếu và số 0](results/balance/preprocessing/special_values.csv), [xử lý nhóm trùng](results/balance/preprocessing/duplicates_by_fold.csv) và [độ ổn định](results/balance/preprocessing/stability.csv) |
| Cảm biến và thời gian | [968 cảm biến](results/balance/signal/sensor_audit.csv), [PCA theo trạm](results/balance/signal/conditional_features.csv) và [đánh giá theo thứ tự thời gian](results/balance/signal/forward.csv) |
| Mô hình theo trạm | [Phân tích tại S33](results/balance/line_detail/scores.csv), [trọng số tổ hợp](results/balance/development/model_checks.csv) và [so sánh theo fold](results/balance/development/folds.csv) |
| Phát hiện bất thường | [Isolation Forest, LOF, Autoencoder, kNN và khoảng cách Mahalanobis](notebooks/04_anomaly_detection.ipynb) |
| Lượng nhãn huấn luyện | [Random Forest và LightGBM với 10%, 25%, 50% và 100% nhãn lỗi](results/target/label_ratio.csv) |
| Đánh giá theo cấu hình đã khóa | [Theo ngưỡng](results/balance/advanced/test_thresholds.csv) và [theo số lượt kiểm tra](results/balance/advanced/test_budgets.csv) |

</details>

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
        ├── development/        Đối chứng và kiểm tra độ ổn định trên OOF
        ├── signal/             Kiểm tra cảm biến và độ ổn định theo thời gian
        ├── neighbors/          Kết quả OOF, ngưỡng và số lượt kiểm tra
        ├── line_detail/        Phân tích mã, thời điểm và mô hình riêng tại S33
        ├── preprocessing/      So sánh các cách tiền xử lý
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

**Xem kết quả có sẵn.** Mở [notebook 06](notebooks/06_tuning_and_ensemble.ipynb) để xem cách chọn ngưỡng và [notebook 08](notebooks/08_error_analysis.ipynb) để xem bảng theo số lượt kiểm tra. Các bảng và biểu đồ đã được lưu cùng [bảng chỉ số của 8 cấu hình](results/balance/neighbors/scores.csv).

**Huấn luyện từ đầu.** Để giữ riêng kết quả đã tải về, mở PowerShell tại thư mục gốc của bản clone. Dùng một thư mục chạy mới, chưa có dữ liệu trung gian hoặc kết quả.

```powershell
New-Item -ItemType Directory -Path ..\DataMining-run\data\raw
Copy-Item -LiteralPath .\notebooks -Destination ..\DataMining-run -Recurse
.\.venv\Scripts\python.exe -m jupyterlab --ServerApp.root_dir=..\DataMining-run
```

Tải và giải nén `train_numeric.csv`, `train_date.csv` và `train_categorical.csv` vào `DataMining-run/data/raw/` theo [hướng dẫn dữ liệu](data/download_data.md). Mỗi notebook tự gọi 00 để thiết lập môi trường.

1. Chạy lần lượt **01 → 06** để tạo dữ liệu, huấn luyện và chọn cấu hình trên OOF.
2. Chạy lại **01** sau **06** để vẽ đầy đủ các biểu đồ dùng đặc trưng đã tạo. Chạy **07** để khai thác luật kết hợp và **08** để xuất phân tích lỗi cùng bảng số lượt kiểm tra.
3. Chạy **09** riêng khi cần đánh giá cấu hình đã khóa. Nếu [tệp đánh giá đã lưu](results/balance/advanced/evaluation_locked.json) có sẵn, notebook kiểm tra cấu hình trước khi hiển thị kết quả.

Các bảng trung gian nằm trong `data/processed/target/`. Riêng thư mục `signal/` chiếm khoảng 3,4 GB. Các thí nghiệm tiền xử lý và lân cận còn tạo thêm dữ liệu trong `preprocessing/` và `neighbors/`.

## Nội dung từng notebook

| Notebook | Công việc |
|---|---|
| [00 · Cấu hình](notebooks/00_setup.ipynb) | Đường dẫn, chia tập, chỉ số và kiểm tra ranh giới thời gian |
| [01 · Khám phá dữ liệu](notebooks/01_eda.ipynb) | Tỷ lệ thiếu, phân phối cảm biến, tỷ lệ lỗi theo thời gian, thứ tự và lộ trình |
| [02 · Tiền xử lý](notebooks/02_split_and_preprocessing.ipynb) | Đọc theo khối, che nhãn Test và lọc cảm biến thiếu trên 95% theo fold |
| [03 · Tạo đặc trưng](notebooks/03_feature_engineering.ipynb) | Số đo, mã kiểm tra, lộ trình, thời gian và [đóng góp của từng nhóm](results/target/ablation.csv) |
| [04 · Phát hiện bất thường](notebooks/04_anomaly_detection.ipynb) | Isolation Forest, LOF, Autoencoder, kNN và khoảng cách Mahalanobis |
| [05 · Phân lớp](notebooks/05_supervised_and_label_ratio.ipynb) | Random Forest, LightGBM, lân cận theo thứ tự và mô hình chuyên biệt S24, S32 |
| [06 · Chọn mô hình](notebooks/06_tuning_and_ensemble.ipynb) | Huấn luyện `extended`, kết hợp điểm và [chọn ngưỡng trên OOF](results/balance/neighbors/scores.csv) |
| [07 · Luật kết hợp](notebooks/07_route_defect_rules.ipynb) | [Tần suất lộ trình](results/target/routes.csv) và [luật FP-Growth](results/target/rules.csv) |
| [08 · Phân tích lỗi](notebooks/08_error_analysis.ipynb) | [20 ngoại lệ](results/balance/advanced/anomaly20_summary.csv), báo nhầm, bỏ sót và [số lượt kiểm tra](results/balance/neighbors/budgets.csv) |
| [09 · Đánh giá Test](notebooks/09_final_evaluation.ipynb) | Kiểm tra cấu hình, Precision@k, Recall@k, PR-AUC, Average Precision và MCC |
