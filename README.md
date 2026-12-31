# DM26-12 · Phát hiện sản phẩm lỗi trên dây chuyền Bosch

Dự án phát hiện sản phẩm lỗi trên dữ liệu [Bosch Production Line Performance](https://www.kaggle.com/competitions/bosch-production-line-performance/data).

> **Lưu ý nhánh `fix/causal-past-pr70-80`:** Pipeline đã được cập nhật để **chống data leak (chỉ giữ thông tin quá khứ nhân quả)**, chọn ngưỡng OOF trên tỷ lệ **`1:1`** với mục tiêu **Precision trong khoảng 70%–80% và tối đa hóa Recall**, và **chỉ đánh giá trên Test `1:1`**. Các bảng số liệu hiện nằm trong `results/` vẫn là **kết quả cũ từ nhánh `main`** (chưa chạy lại trên dữ liệu gốc Bosch sau khi bỏ leak).

## Thay đổi chính trên nhánh hiện tại

1. **Chống data leak — chỉ giữ đặc trưng quá khứ nhân quả** ([00_setup.ipynb](notebooks/00_setup.ipynb), [06_tuning_and_ensemble.ipynb](notebooks/06_tuning_and_ensemble.ipynb)):
   - Vô hiệu hóa việc đọc và ghép `test_date.csv.zip`.
   - Loại bỏ toàn bộ đặc trưng nhìn tương lai / transductive: `ahead_*`, `batch_pair`, `batch_chain`, `batch_last`, cửa sổ đối xứng `batch_*_w`, `count_*_others`, `count_*_pairs`.
   - Thay bằng `build_causal_past_features()` chỉ dùng quá khứ nhân quả:
     - Sản phẩm liền trước `Id - 1`: `behind_pair`, `behind_lead`, `behind_start_gap` (chỉ khi `start_prev <= start_curr`); các cột hoàn tất (`behind_end_gap`, `behind_finish`, `behind_length`, `behind_duration`) chỉ khi `finish_prev < finish_curr`; và `behind_lag_*` / `behind_present_*` chỉ khi `entry_j < finish_curr`.
     - Cửa sổ lùi nửa mở `[t - w, t)` cho `past_count_{st}_{w}`, `past_all_{w}`, `past_behind_pair_{w}`, `past_behind_delay_{w}`.
     - Tách nguồn lịch sử: tập phát triển (`fold >= 0`) **không** tham chiếu dòng `holdout` (`fold < 0`).
   - Thêm `assert_no_leak_features()` để chặn các cột rò rỉ tương lai/transductive ngay trước khi huấn luyện.
   - Bổ sung tham số `qa_lag` trong `past_features()` (mặc định `QA_LAG = 0`, có thể tăng ví dụ `60` nếu nhãn QA có độ trễ); chỉ dùng nhãn của các fold huấn luyện có `finish < t - qa_lag`.

2. **Chọn ngưỡng OOF cho Precision 70%–80%, tối đa hóa Recall** ([08_error_analysis.ipynb](notebooks/08_error_analysis.ipynb)):
   - Quy tắc chính `recall_p70_80` chạy trên dự đoán ngoài fold (OOF) của tập phát triển với trọng số hai lớp bằng nhau (`1:1`), tuyệt đối **không** dùng nhãn Test.
   - Ràng buộc **Precision ∈ [70%, 80%]** và tối đa hóa **Recall**; ưu tiên vùng đệm an toàn **`[72%, 78%]`** (`safe_interior`) để giảm nguy cơ trượt biên khi chấm trên Test `1:1` độc lập. Nếu không có điểm khả thi trong `[72%, 78%]` sẽ lùi về `[70%, 80%]`; nếu vẫn không có sẽ gắn `in_range=False` (`out_of_band`).
   - Lưu thêm quy tắc phụ `balanced` (`max min(Precision, Recall)` trên `1:1`) để đối chiếu và ghi `evaluate_natural=false` vào `protocol.json`.

3. **Chỉ đánh giá trên Test `1:1`** ([09_final_evaluation.ipynb](notebooks/09_final_evaluation.ipynb)):
   - Dùng đúng ngưỡng đã khóa từ notebook `08`, không chỉnh ngưỡng trên nhãn Test.
   - Bỏ qua đánh giá trên Test tỷ lệ tự nhiên (`0,58%`) và bỏ qua `inspection_budgets()` khi `evaluate_natural=false`.
   - Kiểm tra `in_precision_range` (`0.70 <= precision <= 0.80`) cả trên mẫu Test `1:1` chính và qua **1.000 mẫu rút âm ngẫu nhiên** (giữ nguyên toàn bộ sản phẩm lỗi và ngưỡng đã khóa).

## Trạng thái kiểm chứng

- **Đã kiểm chứng trên dữ liệu tổng hợp:** cú pháp AST của cả 4 notebook đã sửa (`00`, `06`, `08`, `09`), bộ chặn `assert_no_leak_features()`, kiểm tra zero holdout leakage và nhân quả bit-for-bit cho quá khứ (`finish <= t_cut`), độ trễ `qa_lag=60`, logic chọn ngưỡng `recall_p70_80`, và smoke test end-to-end cho `score_internal_test()` chế độ chỉ `1:1`.
- **Chưa chạy lại trên dữ liệu gốc Bosch:** cần tải dữ liệu gốc về `data/raw/` và thực thi lại các notebook để cập nhật kết quả thật trong `results/`.

## Kết quả cũ tham khảo (nhánh `main`, trước khi bỏ leak)

Các tệp trong `results/` hiện được sinh từ nhánh `main` (có dùng `test_date.csv.zip`, các biến nhìn tương lai `batch_pair`/`ahead_*` và ngưỡng `reference` cũ), chỉ nên dùng để đối chiếu trước–sau khi chạy lại:

- [test_metrics.csv](results/balance/neighbors/routes/timeline/test_metrics.csv) · [oof_comparison.csv](results/balance/neighbors/routes/timeline/oof_comparison.csv) · [protocol.json](results/balance/neighbors/routes/timeline/protocol.json)
- [inspection_budgets.csv](results/balance/neighbors/routes/timeline/inspection_budgets.csv) · [test_summary.json](results/balance/neighbors/routes/timeline/test_summary.json)

| Mô hình (cũ) | Phân phối | Quy tắc | Ngưỡng | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---:|---:|---:|---:|---:|
| `wide_10` | `1:1` | `reference` | 0.01791413 | 94,46% | 76,89% | 84,78% | 92,14% |
| `wide_10` | `1:1` | `balanced` | 0.00252553 | 83,98% | 84,96% | 84,47% | 92,14% |
| `wide_10` | Tự nhiên (`0,58%`) | `natural` | 0.13465202 | 40,79% | 38,44% | 39,58% | 92,06% |

> Các số liệu trên **chưa** phản ánh hiệu năng sau khi loại bỏ các biến rò rỉ tương lai. Ngoài ra, tập Test `1:1` nội bộ chỉ phản ánh phân phối cân bằng (không phải tỷ lệ lỗi tự nhiên `0,58%`) và từng được quan sát trong quá trình phát triển.

## Cài đặt và chạy lại

Dùng Python 3.13 trên Windows PowerShell:

```powershell
git clone https://github.com/NhatChaMuc/DataMining.git
Set-Location DataMining
git checkout fix/causal-past-pr70-80
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

Đặt `train_numeric.csv`, `train_date.csv`, và `train_categorical.csv` vào `data/raw/` theo [hướng dẫn dữ liệu](data/download_data.md) (**không cần `test_date.csv.zip`**). Mỗi notebook tự gọi [00_setup.ipynb](notebooks/00_setup.ipynb).

- **Chạy từ đầu:** chạy lần lượt `01` → `02` → `03` → `04` → `05` → `06` → `08` → `09` (chạy thêm `07` nếu cần luật kết hợp theo lộ trình).
- **Nếu đã có sẵn cache `data/processed/`:** chỉ cần chạy lại `06` (cells **71–75**) → `08` (cells **24–26**) → `09` (cells **10–13**).
- Có thể tăng hằng `QA_LAG` trong `06_tuning_and_ensemble.ipynb` (cell 75) nếu muốn mô phỏng độ trễ gán nhãn QA chặt hơn.
