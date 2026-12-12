# Tải dữ liệu Bosch

1. Truy cập Kaggle Competition `Bosch Production Line Performance`.
2. Chấp nhận điều khoản cuộc thi và tải `train_numeric.csv.zip`.
3. Giải nén `train_numeric.csv` vào `data/raw/`.
4. Nếu cần đặc trưng thời gian, tải thêm `train_date.csv.zip` và giải nén tương tự.

Không commit file `.csv`, `.zip` hoặc `.parquet` dung lượng lớn. Các file trong
`data/raw/` và `data/processed/` đã được ignore bởi `.gitignore`.

Tệp được kỳ vọng:

```text
data/raw/train_numeric.csv
data/raw/train_date.csv      # tùy chọn
```

