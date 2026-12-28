# DM26-12 · Phát hiện sản phẩm lỗi trên dây chuyền Bosch

Dự án dùng số đo cảm biến, mã kiểm tra và thời điểm đi qua từng trạm để xếp hạng sản phẩm có nguy cơ lỗi (`Response = 1`). Dữ liệu đến từ [Bosch Production Line Performance](https://www.kaggle.com/competitions/bosch-production-line-performance/data). Trong 946.997 sản phẩm thuộc tập phát triển, chỉ 5.503 sản phẩm có lỗi (0,58%).

## Kết quả trên 5 fold phân tầng

**Mức cân bằng cao nhất đạt 28,28% khi có dữ liệu của cả lô.** Khi chỉ tra các sản phẩm trong tập huấn luyện, mức cân bằng đạt **27,06%**. Cả hai cấu hình đều chưa đạt mục tiêu Precision và Recall cùng từ 60% trở lên.

| Cấu hình | Ngưỡng ≈ | Precision | Recall | F1 | AP | min(P, R) |
|---|---:|---:|---:|---:|---:|---:|
| [`mean_within`](results/balance/neighbors/pair_best_ref.json) | 0.09589247 | 27,06% | 27,06% | 27,06% | 21,44% | **27,06%** |
| [`pair_lot`](results/balance/neighbors/pair_best_lot.json) | 0.10277487 | 28,29% | 28,28% | 28,28% | 23,57% | **28,28%** |

- **`mean_within`** lấy trung bình điểm của `pair_ref` và `extended`, chỉ tra bốn fold huấn luyện. Mô hình phát hiện **1.489 lỗi** sau 5.502 lượt kiểm tra, báo nhầm 4.013 và bỏ sót 4.014.
- **`pair_lot`** dùng LightGBM để so sánh số đo từng trạm trên toàn lô phát triển, bao gồm đầu vào chưa gắn nhãn của các sản phẩm khác trong fold đánh giá. Mô hình phát hiện **1.556 lỗi** sau 5.501 lượt kiểm tra, báo nhầm 3.945 và bỏ sót 3.947.

Đây là **dự đoán ngoài fold (OOF)**. Mỗi sản phẩm được chấm bởi mô hình học từ bốn fold còn lại. Việc chọn cấu hình và ngưỡng trên cùng bộ dự đoán có thể khiến kết quả lạc quan. Các đặc trưng so sánh với sản phẩm đứng sau cần dữ liệu ghi nhận muộn hơn, nên cần đánh giá riêng trước khi dùng theo thời gian thực. AP là Average Precision trên toàn bộ thứ hạng. Khi chạy lại, dùng ngưỡng đầy đủ trong tệp JSON của từng cấu hình.

[9 cấu hình](results/balance/neighbors/pair_scores.csv) · [10 lượt huấn luyện theo trạm](results/balance/neighbors/pair_training.csv) · [Chỉ số theo số lượt kiểm tra](results/balance/neighbors/pair_budgets.csv) · [Phân tích lỗi](notebooks/08_error_analysis.ipynb)

![Đường Precision–Recall và phân bố lỗi theo nhóm sản phẩm](results/balance/neighbors/pair_comparison.png)

## Chọn ngưỡng và số lượt kiểm tra

Chọn ngưỡng tối đa hóa **min(Precision, Recall)**, giữ cả nhóm đồng điểm. Nếu nhiều ngưỡng cùng đạt mức cao nhất, ưu tiên F1 cao hơn rồi số cảnh báo ít hơn. Khi có giới hạn số lượt kiểm tra, xếp điểm từ cao xuống thấp và lấy đúng `k` sản phẩm đầu tiên.

| Quy tắc với `pair_lot` | Kiểm tra | Phát hiện đúng | Báo nhầm | Bỏ sót | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Ngưỡng cân bằng | 5.501 | 1.556 | 3.945 | 3.947 | 28,29% | 28,28% |
| Top 0,5% | 4.734 | 1.466 | 3.268 | 4.037 | 30,97% | 26,64% |
| Cố định 5.503 lượt | 5.503 | 1.556 | 3.947 | 3.947 | 28,28% | 28,28% |
| Top 1% | 9.469 | 1.840 | 7.629 | 3.663 | 19,43% | 33,44% |
| Top 2% | 18.939 | 2.280 | 16.659 | 3.223 | 12,04% | 41,43% |

Kiểm tra 1% sản phẩm thay cho ngưỡng cân bằng giúp phát hiện thêm **284 lỗi** và cần thêm **3.968 lượt kiểm tra**. Khi yêu cầu Recall từ 60%, Precision tốt nhất của `pair_lot` là 2,92%. Với Precision từ 60%, Recall tốt nhất là 16,25%.

Để so sánh các cấu hình ở cùng ngân sách, lấy 5.503 lượt kiểm tra, bằng tổng số lỗi trong tập phát triển. Muốn cả hai chỉ số đạt 60%, cần phát hiện ít nhất **3.302 lỗi**. Mô hình `pair_lot` còn thiếu 1.746 lỗi ở mức kiểm tra này.

## EDA và tiền xử lý

**Thứ tự sản phẩm.** Trong 27.105 sản phẩm có sản phẩm kế tiếp cùng mốc bắt đầu và chênh lệch `Id` từ 1 đến 6, có 1.899 lỗi (7,01%). [So sánh số đo theo trạm](results/balance/neighbors/pair_factors.csv) cho thấy 10.791 cặp bắt đầu khác nhau ở S38. Trong nhóm này, sản phẩm đứng trước có 1.044 lỗi (9,67%). Khi số đo trùng từ S0 đến S38, có 837 lỗi trên 16.185 sản phẩm (5,17%). Đây là các liên hệ quan sát được và có thể phụ thuộc cách xuất dữ liệu.

**Sản phẩm trùng nhau.** Trong [647 cặp có cùng số đo và mã nhưng khác nhãn](results/balance/neighbors/pairs.csv), sản phẩm đứng trước mang nhãn lỗi ở 613 cặp. Thông tin về mâu thuẫn nhãn chỉ phục vụ EDA. Khi dự đoán, mô hình có thể dùng số sản phẩm trùng mà không cần biết nhãn của chúng.

[Thời gian và số trạm](results/balance/neighbors/timing.png) · [Khoảng cách theo Id và thời gian](results/balance/neighbors/distances.png) · [Trùng lặp và lộ trình](results/balance/neighbors/patterns.png) · [Tỷ lệ lỗi theo nhóm](results/balance/neighbors/factors.csv)

1. Đọc ba bảng theo khối, đối chiếu `Id` và tạo chữ ký riêng cho số đo và mã để nhận diện nhóm trùng. Loại `Id` gốc, chữ ký, `fold` và `Response` khỏi đầu vào mô hình.
2. Sắp theo `Id`, thời điểm bắt đầu, thời điểm hoàn tất và thời gian trong từng lộ trình. Tính chênh lệch với sản phẩm trước và sau, loại chính dòng đang xét.
3. [Chọn biến trong từng fold huấn luyện](results/balance/neighbors/selection_by_fold.csv). Loại cảm biến thiếu trên 95%. Giữ biến có ít nhất một nhóm từ 200 mẫu, tỷ lệ lỗi chênh tối thiểu 1,35 lần theo một trong hai chiều so với mức nền và độ lệch chuẩn hóa tuyệt đối từ 3.
4. Chọn tối đa 100 cảm biến và 60 trường thời gian, số đếm hoặc lộ trình trước khi bổ sung đặc trưng lân cận. Dùng `float32`, giữ `NaN` cho LightGBM và giữ nguyên tỷ lệ lớp trong cả năm fold. Không dùng SMOTE hoặc thay đổi trọng số lớp trong thí nghiệm này.
5. Với các cặp đã ghép, gộp S0–S23 thành một vùng rồi kiểm tra từng trạm từ S24 đến S38. Ghi nhận vùng đầu tiên có số đo khác nhau, số cảm biến thay đổi, độ trễ giữa các mốc và số sản phẩm khác đi qua trạm trong cùng thời điểm. Nếu không có cặp, giữ `NaN` cho các biến so sánh.

## Đóng góp của đặc trưng lân cận

So sánh các mô hình trong cùng điều kiện tham chiếu. Cột chuyển ngưỡng đo mức cân bằng khi chọn ngưỡng trên bốn phần OOF và áp dụng cho phần còn lại. Cột cuối dùng giới hạn chung 5.503 lượt kiểm tra.

| Cấu hình | Tham chiếu | Cách chấm | min(P, R) | Chuyển ngưỡng | Lỗi phát hiện |
|---|---|---|---:|---:|---:|
| `pair_lot` | Cả lô | So sánh theo trạm, tra cả lô | 28,28% | 28,24% | 1.556 |
| `routed_lot` | Cả lô | Chọn cách kết hợp theo sự hiện diện của cặp | 28,00% | 27,98% | 1.541 |
| `pair_mean` | Cả lô | Trung bình của `extended` và `pair_lot` | 27,81% | 27,83% | 1.530 |
| `pair_expert` | Cả lô | `pair_mean` kết hợp mô hình chuyên biệt | 27,64% | 27,63% | 1.521 |
| `mean_within` | Huấn luyện | Trung bình của `extended` và `pair_ref` | 27,06% | 27,02% | 1.489 |
| `mean_lot` | Cả lô | Trung bình của `lot` và `extended` | 26,97% | 26,95% | 1.484 |
| `pair_ref` | Huấn luyện | So sánh theo trạm, tra tập huấn luyện | 26,97% | 26,89% | 1.484 |
| `extended` | Huấn luyện | Lân cận, chênh lệch và lịch sử | 26,47% | 26,46% | 1.456 |
| `ref_expert` | Huấn luyện | `extended` kết hợp mô hình chuyên biệt | 26,42% | 26,39% | 1.454 |

Với 5.503 lượt kiểm tra, `pair_lot` phát hiện 170 lỗi mà `mean_lot` bỏ sót, đồng thời mất 98 lỗi, tăng ròng **72 lỗi**. [Khoảng 95% theo khối thời gian](results/balance/neighbors/pair_uncertainty.csv) là +32 đến +114 lỗi khi giữ nguyên danh sách cảnh báo. Trong [phân tích theo nhóm](results/balance/neighbors/pair_recovery.csv), riêng nhóm bắt đầu khác nhau tại S38 đóng góp 41 lỗi tăng thêm.

Khi chỉ tra tập huấn luyện, `mean_within` phát hiện thêm 33 lỗi so với `extended` ở cùng 5.503 lượt kiểm tra. Khoảng 95% theo khối thời gian là +9 đến +60 lỗi.

[Chi tiết 45 lần chuyển ngưỡng](results/balance/neighbors/pair_transfer.csv) · [Kết quả các mô hình thành phần](results/balance/neighbors/scores.csv) · [Công thức kết hợp điểm](notebooks/06_tuning_and_ensemble.ipynb)

## Kiểm tra độ ổn định và giới hạn

- **Độ ổn định.** `pair_lot` có mức cân bằng khi chuyển ngưỡng cao hơn `mean_lot` ở 4/5 fold. Quy tắc `routed_lot` được đề xuất sau khi xem phân tích lỗi trên cùng bộ OOF nên kết quả của riêng quy tắc này mang tính thăm dò.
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

**Xem kết quả có sẵn.** Mở [notebook 06](notebooks/06_tuning_and_ensemble.ipynb) để xem cách chọn ngưỡng và [notebook 08](notebooks/08_error_analysis.ipynb) để xem bảng theo số lượt kiểm tra. Các bảng và biểu đồ đã được lưu cùng [bảng chỉ số của 9 cấu hình](results/balance/neighbors/pair_scores.csv).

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
| [06 · Chọn mô hình](notebooks/06_tuning_and_ensemble.ipynb) | Huấn luyện các mô hình lân cận, kết hợp điểm và [chọn ngưỡng trên OOF](results/balance/neighbors/pair_scores.csv) |
| [07 · Luật kết hợp](notebooks/07_route_defect_rules.ipynb) | [Tần suất lộ trình](results/target/routes.csv) và [luật FP-Growth](results/target/rules.csv) |
| [08 · Phân tích lỗi](notebooks/08_error_analysis.ipynb) | [20 ngoại lệ](results/balance/advanced/anomaly20_summary.csv), báo nhầm, bỏ sót và [số lượt kiểm tra](results/balance/neighbors/pair_budgets.csv) |
| [09 · Đánh giá Test](notebooks/09_final_evaluation.ipynb) | Kiểm tra cấu hình, Precision@k, Recall@k, PR-AUC, Average Precision và MCC |
