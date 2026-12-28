# Chuẩn bị dữ liệu Bosch

Truy cập [Bosch Production Line Performance trên Kaggle](https://www.kaggle.com/competitions/bosch-production-line-performance/data) và chấp nhận điều khoản cuộc thi. Để huấn luyện đầy đủ, tải ba bảng có tiền tố `train_` và giải nén vào thư mục `data/raw/` của lần chạy.

| Tệp sau khi giải nén | Nội dung |
|---|---|
| `train_numeric.csv` | Mã sản phẩm, số đo cảm biến và nhãn `Response` |
| `train_date.csv` | Thời điểm đo tại từng trạm dùng để dựng lộ trình và thứ tự xử lý |
| `train_categorical.csv` | Mã kiểm tra theo trạm, gồm các mã dùng cho nhánh S32 |

Giữ nguyên tên tệp và thứ tự dòng để các notebook đối chiếu `Id` giữa ba bảng. Tập Test nội bộ được tách từ dữ liệu có nhãn. Các tệp `test_*` của cuộc thi không tham gia quy trình này.

Thư mục `data/processed/` được tạo khi chạy notebook. Giữ dữ liệu gốc và dữ liệu trung gian trên máy. Xem [hướng dẫn chạy](../README.md#cài-đặt-và-chạy).
