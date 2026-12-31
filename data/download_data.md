# Dữ liệu đầu vào Bosch

Tải dữ liệu từ [Bosch Production Line Performance](https://www.kaggle.com/competitions/bosch-production-line-performance/data) sau khi chấp nhận điều khoản cuộc thi. Đặt các tệp ZIP nguyên dạng trong một thư mục. Tên CSV bên trong phải tương ứng với tên tệp ZIP.

| Tệp | Cách sử dụng |
|---|---|
| `train_numeric.csv.zip` | Số đo cảm biến và nhãn. Nhãn được tách riêng trước khi tạo đầu vào. |
| `train_date.csv.zip` | Thời điểm qua trạm của các sản phẩm có nhãn. |
| `test_date.csv.zip` | Mốc bắt đầu không nhãn của các sản phẩm còn lại trong nhật ký chung. |
| `train_categorical.csv.zip` | Chỉ cần khi dùng `--study-all` để đối chứng mã trạm. |

Để chạy [sáu notebook](../README.md#chạy-lại-bằng-6-notebook), đặt ba ZIP đầu tiên ở `data/raw/` hoặc đặt biến môi trường `BOSCH_RAW` trỏ tới thư mục chứa ZIP trước khi mở Jupyter. Không cần giải nén. Notebook 00 đọc theo khối và lưu dữ liệu trung gian trong `data/processed/notebooks/` cho các bước sau.

Lệnh `python -m online.release --raw "D:\Bosch\data\raw"` dùng thư mục tạm riêng và tự dọn khi kết thúc. Không đưa dữ liệu gốc và dự đoán từng sản phẩm lên GitHub.

Tập test nội bộ là phần cuối theo thời gian của dữ liệu có nhãn. Tệp `test_date.csv.zip` không chứa nhãn và không được chấm điểm. Khi sử dụng ngoài thực tế, cần có nhật ký đầu vào với mã được cấp ngay lúc từng sản phẩm bắt đầu.

[Quy trình và kết quả](../README.md)
