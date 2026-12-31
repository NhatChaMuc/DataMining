# Dữ liệu Bosch cho mô hình trên băng chuyền

Từ [Bosch Production Line Performance](https://www.kaggle.com/competitions/bosch-production-line-performance/data), tải hai tệp sau vào cùng thư mục. Giữ nguyên định dạng ZIP và tên tệp CSV bên trong.

| Tệp ZIP | Tệp bên trong | Công dụng |
|---|---|---|
| `train_date.csv.zip` | `train_date.csv` | Thời điểm ghi nhận tại các trạm |
| `train_numeric.csv.zip` | `train_numeric.csv` | Số đo cảm biến và nhãn lỗi `Response` |

Mặc định lệnh `python -m online.run` tìm hai tệp ở `data/raw/`. Nếu đã có dữ liệu ở nơi khác, chạy từ thư mục gốc dự án và truyền đường dẫn bằng `--raw`.

```powershell
python -m online.run --raw "D:\Bosch\data\raw"
```

Chương trình đọc hai bảng theo từng khối, kiểm tra thứ tự và tính duy nhất của `Id`. Nhãn được lưu riêng với số đo. Dữ liệu tạm được tạo trong `data/processed/` và tự dọn khi chạy xong bằng lệnh trên. Dữ liệu gốc không được đưa lên Git.

## Các notebook nghiên cứu theo lô

Các notebook 00–09 chạy độc lập với quy trình trên. Nếu cần tái lập riêng những thí nghiệm đó, giải nén thêm `train_numeric.csv`, `train_date.csv` và `train_categorical.csv` vào `data/raw/`. Nhánh thời gian theo lô của notebook 06 cần cả `test_date.csv.zip`. Đặc trưng theo lô có thể dùng thông tin quan sát sau thời điểm cần cảnh báo nên không dùng cho dự đoán trực tuyến.

[Xem cách đánh giá mô hình trên băng chuyền](../README.md)
