# DM26-12 · Phát hiện sản phẩm lỗi trên dây chuyền Bosch

Mô hình LightGBM phát cảnh báo khi sản phẩm đi qua **S30 hoặc S41**. Trên tập test theo thời gian, mô hình phát hiện 775 trong 959 lỗi có thể chấm điểm nhưng cũng báo nhầm 186.039 sản phẩm đạt. **Chưa nên dùng mô hình này để tự động loại sản phẩm.**

[Xem notebook chạy trên băng chuyền](notebooks/10_online.ipynb) · [Trọng số và ngưỡng](models/online/protocol.json) · [Kết quả chi tiết](results/online/test_metrics.csv)

## Kết quả theo thứ tự kiểm tra

### 1. Test 1:1

Giữ tất cả sản phẩm lỗi đủ điều kiện ở từng mốc và rút ngẫu nhiên cùng số sản phẩm đạt, không hoàn lại, với seed 2026.

| Thời điểm dự đoán | Số mẫu | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Giữa chuyền · S30/S41 | 1.918 | 49,87% | 80,81% | 61,68% | 0,4764 |
| Cuối chuyền · sau tín hiệu hoàn tất | 1.928 | 64,99% | 46,78% | 54,40% | 0,6515 |

### 2. Test gốc theo tỷ lệ lỗi tự nhiên

Giữ nguyên trọng số và ngưỡng của từng mô hình. Đánh giá tất cả sản phẩm có thể chấm điểm trong giai đoạn test. Các sản phẩm có mặt ở cả hai lượt nhận [cùng điểm dự đoán](results/online/evaluation.json).

| Thời điểm dự đoán | Số mẫu | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Giữa chuyền · S30/S41 | 235.606 | 0,41% | 80,81% | 0,83% | 0,4983 |
| Cuối chuyền · sau tín hiệu hoàn tất | 236.634 | 0,77% | 46,78% | 1,52% | 0,6491 |

Ở S30/S41, mô hình cảnh báo **79,29%** sản phẩm được chấm. Precision gần bằng tỷ lệ lỗi nền 0,407%. Trong 236.634 sản phẩm của giai đoạn test, [1.028 sản phẩm thiếu mốc S30/S41](results/online/coverage.csv), gồm 5 lỗi. Nếu tính cả 5 lỗi này là bỏ sót, Recall toàn chuyền đạt 775/964 = **80,39%**.

Hai bảng trên dùng ngưỡng chính `primary` đã chọn từ validation. Ngưỡng thứ hai `natural` cũng được khóa trước khi chấm test, tối ưu theo tỷ lệ lỗi tự nhiên trên validation. Ở ngưỡng thứ hai, mô hình cuối chuyền phát hiện 75 lỗi và báo nhầm 747 lần trên test gốc, đạt Precision 9,12% và Recall 7,78%.

### Nếu chỉ kiểm tra một phần sản phẩm

Các cặp số là **Precision@k / Recall@k** khi xếp hạng toàn bộ điểm trên test gốc. Đây là mô phỏng ngân sách kiểm tra theo lô. Cảnh báo tại trạm sử dụng ngưỡng cố định và không cần biết thứ hạng của sản phẩm trong tương lai.

| Mốc | Top 0,5% | Top 1% | Top 2% |
|---|---:|---:|---:|
| Giữa chuyền | 0,76% / 0,94% | 0,51% / 1,25% | 0,47% / 2,29% |
| Cuối chuyền | 8,88% / 10,89% | 4,78% / 11,72% | 2,62% / 12,86% |

[Chi tiết ngân sách](results/online/budgets.csv) · [Lượt chấm 1:1](results/online/balanced_first.csv) · [So sánh trên validation](results/online/validation.csv)

## Thông tin có sẵn khi dự đoán

- **Giữa chuyền** (`line`). Chốt sau khi nhận các phép đo cùng mốc thời gian đầu tiên tại S30 hoặc S41. Chỉ dùng thời điểm đến và số đo của chính sản phẩm đã ghi nhận tại các trạm cho phép. Bỏ số đo S24 và S25 vì mỗi trạm có thể có nhiều mốc ghi mà chưa xác định được số đo thuộc mốc nào. Nếu không có tín hiệu S30/S41, mô hình không phát dự đoán.
- **Cuối chuyền** (`exit`). Giả định có tín hiệu kết thúc riêng cho từng sản phẩm trước khi công bố nhãn QA. Ngoài số đo của sản phẩm, mô hình này dùng thống kê các sản phẩm đã hoàn tất ở những mốc sớm hơn. Các cửa sổ đều kết thúc trước mốc hiện tại, không dùng nhãn lỗi.
- Cả hai mô hình không dùng `Id` làm đặc trưng, không ghép sản phẩm liền trước hoặc sau theo mã và không đọc các tệp `test_*` của cuộc thi. `Id` chỉ dùng để kiểm tra sự khớp dòng. “Test gốc” là phần giữ lại từ dữ liệu Bosch có nhãn.

[Kiểm tra thời gian](results/online/audit.json) trên 1.179.724 sản phẩm có mốc S30/S41 cho thấy khi xóa mọi lần đo về sau, toàn bộ đặc trưng được chọn cho dự đoán giữa chuyền vẫn giữ nguyên. Dữ liệu Bosch không cho biết độ trễ truyền tin thực tế. Trước khi triển khai cần đối chiếu thời điểm nhận tín hiệu với nhật ký vận hành và kiểm chứng trên một lô mới.

## Chia dữ liệu và chọn mô hình

1. Chia theo thời điểm bắt đầu ở phân vị 60% và 80%. Đơn vị thời gian trong mã bằng 0,01 đơn vị Bosch. Train kết thúc trước 99.142, validation bắt đầu từ 99.142 và kết thúc trước 135.656, test bắt đầu từ 135.656. Trong 1.183.747 sản phẩm, loại 582 dòng không có thời gian và 22.196 dòng đi qua ranh giới giữa hai giai đoạn. Các sản phẩm bắt đầu cùng lúc không bị phân tán giữa các tập.
2. Xếp hạng biến bằng LightGBM trên train, giữ tối đa 125 biến. Huấn luyện bốn mô hình với tỷ lệ lấy mẫu lỗi/đạt lần lượt 1:10, 1:10, 1:30 và 1:30. Hiệu chỉnh điểm theo xác suất lấy mẫu trước khi lấy trung bình.
3. So sánh các tổ hợp từ một đến bốn mô hình trên validation. Chọn ngưỡng chính tối đa hóa `min(Precision, Recall)` sau khi cho hai lớp tổng trọng số bằng nhau. Chỉ dùng thêm thống kê sản lượng nếu chỉ số này tăng ít nhất 1 điểm phần trăm. Chốt mô hình và cả hai ngưỡng trước khi đánh giá test.
4. Kiểm tra dữ liệu tương lai, chấm 1:1 rồi chấm tỷ lệ tự nhiên. Tập test theo thời gian được tách từ bộ dữ liệu đã dùng trong các lần nghiên cứu, chưa phải một lô độc lập mới thu thập.

[Phân chia train và validation](results/online/development.csv) · [Tạo đặc trưng](online/features.py) · [Huấn luyện](online/train.py) · [Kiểm tra rò rỉ](online/audit.py) · [Chấm điểm](online/evaluate.py)

## Chạy lại

Dùng Python 3.13 và [hai tệp ZIP gốc](data/download_data.md). Từ thư mục gốc dự án, chạy các lệnh PowerShell sau. Thay đường dẫn ở dòng cuối bằng thư mục chứa dữ liệu.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-online.txt
.\.venv\Scripts\python.exe -m unittest online.test_online
.\.venv\Scripts\python.exe -m online.run --raw "D:\Bosch\data\raw"
```

Lệnh cuối tạo lại trọng số trong `models/online/` và các bảng trong `results/online/`. Nếu chỉ cần xem kết quả, mở [notebook 10](notebooks/10_online.ipynb) trực tiếp trên GitHub.

Các notebook 00–09 và kết quả ngoài `results/online/` thuộc hướng nghiên cứu theo lô. Chúng không tham gia huấn luyện hay chấm điểm hai mô hình trên băng chuyền.
