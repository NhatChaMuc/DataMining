# DM26-12 · Phát hiện sản phẩm lỗi trên dây chuyền Bosch

**Một sản phẩm, một quyết định.** LightGBM `live_start` chấm một lần khi sản phẩm kết thúc chu kỳ, trước khi biết kết quả kiểm định. Mô hình dùng số đo tích lũy trên chuyền và nhật ký thời gian đã có tại thời điểm chấm.

## Kết quả chính trên test 1:1

| Mô hình | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| LightGBM `live_start` | **73,98%** | **82,57%** | 78,04% | 85,92% |

Mô hình phát hiện **796 trong 964 lỗi**, bỏ sót 168 lỗi và báo nhầm 280 trong 964 sản phẩm đạt. Kết quả đạt đồng thời mục tiêu 70% < Precision < 80% và Recall ≥ 70% ở cùng ngưỡng.

**Điều kiện áp dụng.** Mã sản phẩm phải có ngay lúc vào chuyền và nhật ký phải được ghi đúng lúc. Nếu mã được cấp sau kiểm định hoặc thời gian được ghi hồi tố, đặc trưng ghép cặp có thể làm lộ thông tin tương lai. Dữ liệu Bosch không có thời điểm máy chủ thật sự nhận sự kiện. Cần xác minh giả định này trên dây chuyền trước khi triển khai.

[Notebook kết quả](notebooks/05_final_evaluation.ipynb) · [Trọng số](models/online/live_start.txt) · [Ngưỡng đã khóa](models/online/decision.json) · [Bảng chỉ số](results/online/decision/metrics.csv)

## Cách đánh giá

- Chia theo thời điểm bắt đầu sản xuất, dùng phân vị 60% và 80% làm ranh giới. Loại 582 dòng thiếu thời gian và 22.196 sản phẩm cắt qua ranh giới. Train có 690.157 sản phẩm, validation có 234.178 và test có 236.634.
- Huấn luyện LightGBM trên train với tỷ lệ 1 lỗi / 12 sản phẩm đạt. Chọn ngưỡng trên toàn bộ validation và từng phần ba theo thời gian, cho hai lớp tổng trọng số bằng nhau. Trong các ngưỡng thỏa cả hai điều kiện, lấy ngưỡng có Recall chung cao nhất. [Precision trên validation đạt 74,77% và Recall đạt 83,99%](results/online/decision/validation.csv).
- Dùng thứ hạng so với điểm của 10 khối thời gian đã khép lại, mỗi khối 240 bước. Phát cảnh báo khi thứ hạng từ **0,728255** trở lên. Đây là phân vị lịch sử. Mã chạy dùng ngưỡng đầy đủ đã lưu.
- Chốt điểm trước khi mở nhãn test. Chấm 1:1 trước bằng cách giữ toàn bộ lỗi và rút ngẫu nhiên 964 sản phẩm đạt, không hoàn lại, seed 2026. Sau đó dùng chính các dự đoán ấy để đối chiếu trên tỷ lệ tự nhiên.

**Tham chiếu trên test gốc.** Precision đạt 1,16%, Recall đạt 82,57% với 67.810 báo nhầm. Tỷ lệ lỗi nền khoảng 0,407%. Precision trên mẫu 1:1 không đại diện cho dây chuyền có tỷ lệ lỗi này. Giai đoạn test đã được dùng trong các thí nghiệm trước nên cần xác nhận lại trên lô mới độc lập.

Khi chỉ thay đổi mẫu sản phẩm đạt và giữ cố định 964 lỗi, mô hình và ngưỡng, [khoảng trung tâm 95% của Precision](results/online/decision/sensitivity.json) là 72,30–76,10%. Khoảng này chỉ mô tả biến động do lấy mẫu trên cùng tập test.

## Tiền xử lý và kiểm tra rò rỉ

1. Đọc dữ liệu theo khối và kiểm tra thứ tự mã. Đánh giá [882 cảm biến](results/online/development_audit/sensor_profiles.csv) theo mức thiếu, phân vị và dịch chuyển phân phối. Dùng train để xếp hạng cảm biến và đặt giới hạn phân vị. Giữ giá trị thiếu cho LightGBM.
2. Tính độ lệch so với các sản phẩm hoàn tất trước đó, thời gian qua trạm và số đo cực trị. Chỉ lấy số đo S24/S25 nếu trạm đã ghi xong trước lúc sản phẩm kết thúc.
3. Bổ sung mốc bắt đầu từ `test_date.csv.zip` không nhãn của cuộc thi. Tra hai mã liền kề trong các lượt **đã bắt đầu trước** quyết định hiện tại, kiểm tra có trùng mốc bắt đầu hay không. Mã gốc, tên tệp, nhãn và thời điểm hoàn tất của sản phẩm liền kề không phải đầu vào mô hình.
4. [Phát lại nhật ký](results/online/decision/audit.json) theo 71.174 mốc kết thúc và đối chiếu đặc trưng của 1.160.969 dòng. Kiểm tra lại thứ hạng sau khi cắt bỏ các khối tương lai.

Các phép đối chứng cho thấy giả định về thời điểm nhận mã có ảnh hưởng lớn. Nếu chỉ thấy sản phẩm khác sau khi chúng hoàn tất, trên validation quy về 1:1, Precision cao nhất khi yêu cầu Recall ≥ 70% chỉ đạt **56,60%** với điểm thô.

[So sánh cách tiền xử lý](results/online/development_audit/comparison.csv) · [Phân tích theo tuyến](results/online/development_audit/routes.csv) · [Đối chứng nhật ký](results/online/development_audit/external_comparison.csv) · [So sánh ngưỡng](results/online/development_audit/external_calibration.csv)

## Chạy lại bằng 6 notebook

Dùng Python 3.13. Chuẩn bị [ba tệp ZIP gốc](data/download_data.md) và chạy các lệnh sau từ thư mục gốc trên PowerShell. Đổi đường dẫn `BOSCH_RAW` theo vị trí dữ liệu hoặc bỏ dòng này nếu các ZIP nằm trong `data/raw/`.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:BOSCH_RAW = "D:\Bosch\data\raw"
.\.venv\Scripts\python.exe -m jupyterlab
```

Mở lần lượt các notebook từ 00 đến 05, chọn **Run All** và đợi từng notebook hoàn tất. Có thể tắt kernel sau mỗi notebook để trả lại bộ nhớ. Các bước trao đổi dữ liệu qua `data/processed/notebooks/`.

| Thứ tự | Thao tác | Kết quả |
|---|---|---|
| [00 · Chuẩn bị](notebooks/00_setup.ipynb) | Đọc ZIP theo khối, tách nhãn, chia tập theo thời gian | [Kích thước từng tập](results/online/notebooks/split.csv) |
| [01 · EDA](notebooks/01_eda.ipynb) | Phân tích tỷ lệ lỗi theo thời gian, trạm và tổ hợp trạm bằng FP-Growth | [Luật lộ trình](results/online/notebooks/rules.csv) |
| [02 · Tiền xử lý](notebooks/02_split_and_preprocessing.ipynb) | Kiểm tra độ thiếu, độ lệch phân phối, tạo đặc trưng và phát lại nhật ký | [Hồ sơ cảm biến](results/online/development_audit/sensor_profiles.csv) |
| [03 · Mô hình đối chứng](notebooks/03_anomaly_and_baselines.ipynb) | Chạy Isolation Forest, LOF, Autoencoder, Random Forest và LightGBM cơ sở | [Điểm validation](results/online/notebooks/validation_baselines.csv) · [Tỷ lệ nhãn](results/online/notebooks/label_ratio.csv) |
| [04 · Huấn luyện](notebooks/04_training_and_validation.ipynb) | Huấn luyện LightGBM với bốn cách dùng nhật ký, chọn mô hình và khóa ngưỡng trên validation | [So sánh các cấu hình](results/online/development_audit/external_calibration.csv) |
| [05 · Đánh giá](notebooks/05_final_evaluation.ipynb) | Chấm test 1:1 rồi đối chiếu test gốc, phân tích lỗi và so sánh khi giới hạn số lượt kiểm tra | [Chỉ số](results/online/decision/metrics.csv) · [Lỗi theo tuyến](results/online/notebooks/errors_by_route.csv) · [Giới hạn kiểm tra](results/online/notebooks/budgets.csv) |

Notebook 04 ghi trọng số và ngưỡng vào `models/online/`. Notebook 05 kiểm tra chúng trước và sau khi chấm. Danh sách 20 cảnh báo bất thường ở bước 03 chỉ lưu mã sản phẩm trong tệp cục bộ `data/processed/notebooks/top20.csv`.

### Chạy bằng dòng lệnh

Sau khi cài đặt như trên, có thể kiểm tra mã và chấm với mô hình đã lưu bằng hai lệnh sau.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s online -t .
.\.venv\Scripts\python.exe -m online.release --raw "$env:BOSCH_RAW"
```

Nếu dùng `data/raw/`, có thể bỏ `--raw "$env:BOSCH_RAW"`. Thêm `--refit` để huấn luyện lại mô hình chính hoặc `--study-all` để khảo sát thêm các phương án tiền xử lý. Chế độ dòng lệnh dùng thư mục tạm riêng.
