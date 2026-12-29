# Chuẩn bị dữ liệu Bosch

Truy cập [Bosch Production Line Performance trên Kaggle](https://www.kaggle.com/competitions/bosch-production-line-performance/data) và chấp nhận điều khoản cuộc thi. Để huấn luyện đầy đủ, tải ba bảng có tiền tố `train_` và giải nén vào thư mục `data/raw/` của lần chạy. Đặt thêm tệp `test_date.csv.zip` nguyên dạng vào cùng thư mục để chạy nhánh thời gian toàn lô.

| Tệp đầu vào | Nội dung |
|---|---|
| `train_numeric.csv` | Mã sản phẩm, số đo cảm biến và nhãn `Response` |
| `train_date.csv` | Thời điểm đo tại từng trạm dùng để dựng lộ trình và thứ tự xử lý |
| `train_categorical.csv` | Mã kiểm tra theo trạm, gồm các mã dùng cho nhánh S32 |
| `test_date.csv.zip` | Thời điểm chưa gắn nhãn của các sản phẩm bổ sung, giữ nguyên tệp ZIP |

Giữ nguyên tên tệp và thứ tự dòng để các notebook đối chiếu `Id` giữa ba bảng. Tập Test nội bộ được tách từ dữ liệu có nhãn. Nhánh thời gian toàn lô chỉ đọc các thời điểm không nhãn trong `test_date.csv.zip` của cuộc thi để xác định sản phẩm lân cận. Nhánh này không sử dụng `test_numeric.csv`, `test_categorical.csv` hoặc thông tin một sản phẩm thuộc tệp nào làm biến dự đoán.

Thư mục `data/processed/` được tạo khi chạy notebook. Giữ dữ liệu gốc và dữ liệu trung gian trên máy. Xem [hướng dẫn chạy](../README.md#cài-đặt-và-chạy).
