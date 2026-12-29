# DM26-12 · Phát hiện sản phẩm lỗi trên dây chuyền Bosch

Dự án so sánh phát hiện bất thường và phân lớp có giám sát trên dữ liệu [Bosch Production Line Performance](https://www.kaggle.com/competitions/bosch-production-line-performance/data). Mục tiêu là tìm được nhiều sản phẩm lỗi nhất trong số lượt kiểm tra cho phép.

**Khi chỉ kiểm tra 1% sản phẩm**, LightGBM `wide_10` phát hiện **636 trong 1.376 lỗi** sau 2.367 lượt kiểm tra. Precision@1% đạt **26,87%** và Recall@1% đạt **46,22%** trên tập test có tỷ lệ lỗi tự nhiên.

## Kết quả của LightGBM

`wide_10` dùng 200 biến và lấy mẫu train theo tỷ lệ **1 sản phẩm lỗi trên 10 sản phẩm đạt**. `thin_1` dùng 30 biến và được huấn luyện theo tỷ lệ 1:1. Các tỷ lệ trong bảng được viết theo thứ tự sản phẩm lỗi / sản phẩm đạt.

| Mô hình | Train | Test | Mục tiêu | Ngưỡng | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---:|---:|---:|---:|---:|
| `wide_10` | 1:10 | 1:1 | Tham chiếu | 0.01791413 | 94,46% | 76,89% | 84,78% | 92,14% |
| `wide_10` | 1:10 | 1:1 | Cân bằng | 0.00252553 | 83,98% | 84,96% | 84,47% | 92,14% |
| `wide_10` | 1:10 | Tự nhiên | Cân bằng | 0.13465202 | 40,79% | 38,44% | 39,58% | 92,06% |
| `thin_1` | 1:1 | 1:1 | Tham chiếu | 0.01923755 | 93,95% | 77,83% | 85,14% | 92,01% |

Với **test 1:1**, `wide_10` đạt **94,46% Precision và 76,89% Recall** tại ngưỡng tham chiếu. Hạ ngưỡng xuống 0.00252553 giúp phát hiện thêm 111 lỗi và tạo thêm 161 cảnh báo nhầm. Khi ước tính khối lượng kiểm tra trên dây chuyền có tỷ lệ lỗi khoảng 0,58%, dùng kết quả ở tỷ lệ tự nhiên.

[Bảng kết quả đầy đủ](results/balance/neighbors/routes/timeline/test_metrics.csv) · [Ngưỡng và mục tiêu](results/balance/neighbors/routes/timeline/protocol.json) · [Tỷ lệ lấy mẫu train](results/balance/neighbors/routes/timeline/training.csv)

## So sánh theo số lượt kiểm tra

Ba cột Top 0,5%, 1% và 2% ghi **Precision@k / Recall@k** khi kiểm tra các sản phẩm có điểm rủi ro cao nhất trên cùng tập test tự nhiên. PR-AUC đo trên toàn bộ thứ hạng. MCC được tính tại mức kiểm tra 1%.

| Phương pháp | Top 0,5% | Top 1% | Top 2% | PR-AUC | MCC@1% |
|---|---:|---:|---:|---:|---:|
| Isolation Forest | 0,85% / 0,73% | 0,80% / 1,38% | 0,84% / 2,91% | 0,0063 | 0,0029 |
| Local Outlier Factor | 0,59% / 0,51% | 0,72% / 1,24% | 0,82% / 2,83% | 0,0080 | 0,0018 |
| Random Forest | 18,51% / 15,92% | 11,36% / 19,55% | 6,55% / 22,53% | 0,0652 | 0,1426 |
| LightGBM cơ sở | 17,50% / 15,04% | 9,97% / 17,15% | 5,85% / 20,13% | 0,0621 | 0,1241 |
| LightGBM `wide_10` | 43,36% / 37,28% | 26,87% / 46,22% | 17,25% / 59,38% | 0,3819 | 0,3475 |

Isolation Forest và LOF chỉ học từ sản phẩm đạt. Các mô hình phân lớp dùng nhãn lỗi. Riêng `wide_10` có thêm thông tin thời gian của cả lô, nên chênh lệch còn phản ánh sự khác biệt về dữ liệu đầu vào.

[Đối chiếu 15 kết quả theo mức kiểm tra](results/balance/neighbors/routes/timeline/inspection_budgets.csv) · [20 trường hợp bất thường](results/balance/advanced/anomaly20_summary.csv) · [Tỷ lệ lỗi theo lộ trình](results/target/routes.csv)

## Ảnh hưởng của số nhãn lỗi

Bảng ghi Recall@1% trên tập phát triển khi thay đổi tỷ lệ nhãn lỗi dùng để huấn luyện hai mô hình cơ sở.

| Mô hình | 10% nhãn lỗi | 25% | 50% | 100% |
|---|---:|---:|---:|---:|
| Random Forest | 12,92% | 16,50% | 17,81% | 18,92% |
| LightGBM cơ sở | 16,15% | 16,72% | 17,30% | 17,72% |

[Chi tiết thí nghiệm nhãn](results/target/label_ratio.csv) · [Luật kết hợp theo lộ trình](results/target/rules.csv)

## Dữ liệu và huấn luyện

1. Đọc dữ liệu theo khối, ghép theo `Id`, loại cảm biến thiếu trên 95% trong phần huấn luyện và giữ giá trị thiếu cho LightGBM.
2. Dùng các mốc trong `test_date.csv.zip` không nhãn của cuộc thi để xác định sản phẩm liền kề. Trong 5.503 lỗi ở tập phát triển, [4.200 sản phẩm](results/balance/neighbors/routes/timeline/pairs.csv) bắt đầu cùng lúc với sản phẩm có `Id` liền sau. Loại `Id` gốc và nguồn tệp khỏi đầu vào mô hình.
3. Chia tập phát triển thành 5 fold phân tầng. Mỗi lượt chọn biến, lấy mẫu giảm lớp đa số và huấn luyện trên 4 fold. Dùng [dự đoán ngoài fold (OOF)](results/balance/neighbors/routes/timeline/oof_comparison.csv) để chọn mô hình và ngưỡng.
4. Với mục tiêu tham chiếu, tối đa hóa giá trị nhỏ hơn giữa Precision/92,27% và Recall/74,51%. Với mục tiêu cân bằng, tối đa hóa `min(Precision, Recall)`.

**Giới hạn áp dụng.** Mô hình cần dữ liệu của sản phẩm đứng sau và giả định nhãn kiểm định trước đó đã có khi sản phẩm hoàn tất. Tập test nội bộ từng được dùng trong quá trình phát triển. Cần kiểm chứng trên lô mới trước khi triển khai.

Các thí nghiệm bổ sung nằm trong [tiền xử lý](results/balance/preprocessing/ablation.csv), [mô hình theo trạm](results/balance/neighbors/routes/scores.csv) và [undersampling](results/balance/neighbors/routes/undersample/scores.csv).

## Cài đặt và chạy

Dùng Python 3.13. Các lệnh dưới đây dành cho PowerShell trên Windows.

```powershell
git clone https://github.com/NhatChaMuc/DataMining.git
Set-Location DataMining
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

**Xem kết quả có sẵn.** Mở [notebook 08](notebooks/08_error_analysis.ipynb) để xem cách chọn ngưỡng và [notebook 09](notebooks/09_final_evaluation.ipynb) để xem kết quả chấm điểm.

**Huấn luyện từ đầu.** Để giữ riêng kết quả đã tải về, mở PowerShell tại thư mục gốc của bản clone. Dùng một thư mục chạy mới, chưa có dữ liệu trung gian hoặc kết quả.

```powershell
New-Item -ItemType Directory -Path ..\DataMining-run\data\raw
Copy-Item -LiteralPath .\notebooks -Destination ..\DataMining-run -Recurse
.\.venv\Scripts\python.exe -m jupyterlab --ServerApp.root_dir=..\DataMining-run
```

Tải và giải nén `train_numeric.csv`, `train_date.csv` và `train_categorical.csv` vào `DataMining-run/data/raw/` theo [hướng dẫn dữ liệu](data/download_data.md). Đặt `test_date.csv.zip` nguyên dạng trong cùng thư mục. Mỗi notebook tự gọi [00](notebooks/00_setup.ipynb) để thiết lập môi trường.

1. Chạy **01 → 06** lần lượt để [khám phá dữ liệu](notebooks/01_eda.ipynb), [tiền xử lý](notebooks/02_split_and_preprocessing.ipynb), [tạo đặc trưng](notebooks/03_feature_engineering.ipynb), [phát hiện bất thường](notebooks/04_anomaly_detection.ipynb), [phân lớp](notebooks/05_supervised_and_label_ratio.ipynb) và [huấn luyện mô hình theo lô](notebooks/06_tuning_and_ensemble.ipynb).
2. Chạy lại **01** sau **06** để vẽ đầy đủ các biểu đồ dùng đặc trưng đã tạo. Chạy [07](notebooks/07_route_defect_rules.ipynb) để khai thác luật kết hợp và **08** để phân tích lỗi, chọn mô hình và lưu ngưỡng OOF.
3. Chạy **09** để đánh giá theo cấu hình từ bước 08. Kết quả chính nằm ở phần cuối của notebook.

Dữ liệu gốc, điểm dự đoán từng sản phẩm và trọng số mô hình được lưu trên máy. Thư mục `results/` chứa các bảng tổng hợp và [kết quả chính](results/balance/neighbors/routes/timeline/test_summary.json).
