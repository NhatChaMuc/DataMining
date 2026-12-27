# Pipeline nâng cấp
Pipeline mới nằm độc lập với 5 notebook gốc. Mục tiêu là **phân loại theo ngưỡng
linh hoạt**, không thay đổi định nghĩa Precision@1% / Recall@1%. Pipeline
chọn operating point trên validation/calibration theo ngưỡng tối thiểu
Precision 55% và Recall 45%; mục tiêu chưa được bảo đảm trên dữ liệu Bosch
thật. Có thể đặt ngưỡng cao hơn bằng `--target-precision` và `--target-recall`.

## Cài đặt và dữ liệu (Windows PowerShell)

Từ thư mục dự án, sau khi cập nhật code từ nhánh nâng cấp:

```powershell
cd C:\Users\nhatn\Downloads\DM_12
python -m pip install -r requirements-upgrade.txt
```

Tải và giải nén từ bộ dữ liệu Bosch Production Line Performance (Kaggle):

- `data/raw/train_numeric.csv` (bắt buộc)
- `data/raw/train_date.csv` (rất khuyến nghị)
- `data/raw/train_categorical.csv` (khuyến nghị)

CSV phụ phải có thứ tự ID giống CSV numeric. Pipeline kiểm tra ID từng chunk
và dừng nếu lệch; không ghép theo vị trí mù quáng. Nếu thiếu CSV phụ, pipeline
vẫn chạy nhưng manifest ghi rõ nguồn bị thiếu. Không tự tạo dữ liệu giả để
thay thế.

## Chạy thực nghiệm

Cấu hình offline đề xuất khi toàn bộ lô sản phẩm đã có dữ liệu đo lường:

```powershell
python run_upgrade.py prepare --batch-context --include-id --normal-fraction 0.5
python run_upgrade.py train --models lgbm xgb cat --threads 4 --estimators 1500
```

Cờ `--batch-context` tạo khoảng cách ID và thời gian đến các sản phẩm lân cận
trong toàn bộ lô, chỉ từ covariate, không dùng Response. Đây là giả định offline
(transductive): có thể sử dụng covariate của các sản phẩm Test, kể cả sản phẩm
đến sau. **Không sử dụng cờ này nếu dự đoán online tại thời điểm sản phẩm vừa xuất
hiện.** Cờ `--include-id` cho phép học proxy theo ID; cần đối chiếu phiên bản không
dùng ID vì mối liên hệ có thể không bền khi triển khai dây chuyền khác.

Chạy phiên bản row-only để đối chiếu với một giả định triển khai nghiêm ngặt hơn:

```powershell
python run_upgrade.py all --prepared data/processed/upgrade_rowonly --output results/upgrade_rowonly --models lgbm xgb cat
```

Hai cấu hình phải được quyết định trước khi đánh giá test nếu muốn báo cáo so
sánh công bằng; tránh chọn cấu hình dựa vào kết quả test. Seed 42 tái tạo tập Test
của notebook gốc (đã từng được quan sát, nên không phải holdout hoàn toàn mới).
Để có kết luận triển khai đáng tin cậy, cần dữ liệu sản xuất mới và đánh giá
out-of-time theo lô/thời gian.

Máy ít RAM: giảm `--chunksize 5000 --normal-fraction 0.25` lúc prepare, và
`--models lgbm --threads 2 --estimators 800` lúc train. Đọc CSV theo chunk,
nhưng bộ huấn luyện cần nạp một partition feature vào RAM; lượng RAM thực tế
phụ thuộc số cột và model. Không bảo đảm 8 GB đủ cho cấu hình đầy đủ.
Nếu chạy lại, dùng đường dẫn `--prepared` và `--output` mới (không ghi đè
thí nghiệm cũ). Cấu hình mặc định không dùng context/ID.

## Phương pháp

1. Phân tầng theo Response: Test 20% (hash seed 42 như bản gốc). Từ phần còn
   lại, Validation và Calibration mỗi tập 10%; giữ nguyên phân bố tại cả
   ba tập đánh giá. Train lấy toàn bộ defect còn lại và một phần normal
   (mặc định 50%; có thể tăng 100% nếu đủ RAM).
2. Không loại toàn bộ các cột thiếu >95%: một trạm hiếm vẫn có thể hữu ích.
   Chỉ loại cột không biến thiên trên Train; giữ missing value tự nhiên.
3. Numeric: các cột cảm biến gốc, số phép đo, route và mean/std/min/max
   theo trạm. Date: thời gian bắt đầu/kết thúc, thời lượng, offset và số
   lần đo theo trạm/dây chuyền. Categorical: số giá trị có mặt và chữ ký
   hash ổn định theo trạm; đây là nén thông tin, không phải mã hóa đầy đủ
   danh mục (có rủi ro va chạm hash và thứ tự số nhân tạo).
4. LightGBM: ba cấu hình độ sâu/độ mất cân bằng; XGBoost và CatBoost tùy chọn.
   Early stopping theo PR trên Validation. Chọn mô hình hoặc ensemble dựa
   trên khả năng đạt đồng thời hai mục tiêu tại Validation. Mặc định là
   Precision ≥55% và Recall ≥45%. Không tune Test.
5. Chọn ngưỡng trên Calibration riêng: nếu đạt mục tiêu, ưu tiên Recall
   cao nhất; nếu không, tối đa hóa mức đạt mục tiêu nhỏ hơn (Precision/mục
   tiêu Precision, Recall/mục tiêu Recall). Các điểm bằng score được xử lý
   cùng nhóm.
6. Khóa ngưỡng, model và feature list, sau đó đánh giá Test. Không điều chỉnh
   ngưỡng dựa vào nhãn Test; báo `target_met: false` nếu chưa đạt.
   Score mô hình có trọng số không nhất thiết là xác suất đã hiệu chuẩn.

## Kết quả

Trong `results/upgrade_v1/`:

- `report.json`: nguồn dữ liệu, số dòng, lựa chọn ensemble, calibration và test.
- `locked_model.json`: feature list, trọng số ensemble và ngưỡng cố định trước test.
- `operating_points.csv`: Precision, Recall, tỷ lệ được gắn cờ, mục tiêu đạt/chưa đạt.
- `fixed_budgets.csv`: Precision@k, Recall@k và trần precision cho 0.5%, 1%, 2%.
- `test_scores.parquet`: ID, label thật, score, flag tại ngưỡng đã khóa.
- `*.joblib`: model nội bộ, chỉ load artifact đáng tin cậy do chính pipeline tạo.

Trên Test gốc, 1.376 lỗi / 236.750 sản phẩm và k=2.368 ở ngân sách 1%;
Precision@1% tối đa 58,11% kể cả mô hình hoàn hảo. Mục tiêu Precision 55% /
Recall 45% được chọn tại ngưỡng linh hoạt, nhưng không thể cam kết trên dữ
liệu thật trước khi huấn luyện.

## Kiểm thử

```powershell
python -m unittest discover -s tests -v
```

Bao gồm kiểm tra phân tầng/test giống bản gốc, ngưỡng với score trùng,
trần Precision@k, từ chối CSV lệch ID và smoke test toàn pipeline trên dữ
liệu tổng hợp (HistGradientBoosting). Smoke test chỉ chứng minh luồng code,
không chứng minh chất lượng mô hình Bosch.
