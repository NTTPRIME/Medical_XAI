# Dataset: ptb-xl-ecg-image-gmc2024

- Nguồn chính thức (Kaggle): https://www.kaggle.com/datasets/bjoernjostein/ptb-xl-ecg-image-gmc2024/data?select=01000
- Tải qua Kaggle CLI: `kaggle datasets download -d bjoernjostein/ptb-xl-ecg-image-gmc2024 -p data\ptb-xl-ecg-image-gmc2024 --unzip`
- Cấu trúc kỳ vọng: `NORM/`, `ABH/`, `MI/`, `HMI/` (ảnh 12 chuyển đạo; lưu ý bộ gốc trên Kaggle có thể chia theo thư mục record như `01000/` nên cần ánh xạ đúng về 4 lớp nếu script đọc trực tiếp)
- Lưu ý: Không đẩy ảnh gốc lên Git; dùng `sample_set/` để chạy kiểm thử nhanh.
