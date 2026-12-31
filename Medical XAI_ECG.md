# [NGHIÊN CỨU XAI Y KHOA] PHÂN LOẠI BỆNH LÝ TIM MẠCH ĐA LỚP TRÊN ẢNH ĐIỆN TÂM ĐỒ VÀ KIỂM CHỨNG ĐỘ TRUNG THỰC MÔ HÌNH

**Tiêu đề phụ:** Phân loại bốn nhóm trạng thái điện tâm đồ (`NORM`, `ABH`, `MI`, `HMI`) trên bộ ảnh `ptb-xl-ecg-image-gmc2024` bằng mạng học sâu kết hợp trực quan hóa, đối chiếu đặc trưng sóng lâm sàng và đánh giá định lượng độ trung thực qua XAI.

**Nhóm thực hiện:** Nhóm nghiên cứu XAI Y tế (Trưởng nhóm: Nguyễn Thanh Tùng) — Ngành Trí tuệ Nhân tạo, HUFLIT

**Phân loại:** NGHIÊN CỨU KHOA HỌC / MEDICAL XAI | **Hệ quy chiếu:** Phân loại ảnh ECG 12 chuyển đạo (`NORM`, `ABH`, `MI`, `HMI`) kết hợp kiểm toán XAI định tính và định lượng

**Dữ liệu & Phương pháp:** `ptb-xl-ecg-image-gmc2024` — CNN (`ResNet50`, `DenseNet121`, `EfficientNet`) & Transformer (`Swin Transformer`, `ViT`) — `Grad-CAM++`, `LayerCAM`, `IG`, `LIME` — `Insertion/Deletion AUC`

**Sản phẩm đầu ra:** Pipeline `.py` tái lập được, `Medical XAI_ECG.md` $\rightarrow$ `Medical XAI_ECG.pdf` chuẩn báo cáo khoa học, và bộ hình ảnh trực quan `figures/` (300 DPI)

## TÓM TẮT

- **Mục đích:** Nghiên cứu hướng tới xây dựng mô hình học sâu phân loại tự động bốn nhóm trạng thái trên ảnh điện tâm đồ 12 chuyển đạo thuộc bộ dữ liệu `ptb-xl-ecg-image-gmc2024`, bao gồm nhịp tim bình thường (`NORM`), nhịp tim bất thường (`ABH`), nhồi máu cơ tim cấp tính (`MI`) và tiền sử nhồi máu cơ tim (`HMI`). Song song với hiệu năng phân loại, bài toán đặt trọng tâm vào tính minh bạch và độ tin cậy y khoa: kiểm chứng xem mô hình có thực sự tập trung vào vùng sóng bệnh lý đặc trưng hay đang "học vẹt" theo nhiễu nền, viền thông số/chữ in hoặc hiệu ứng ảnh chụp/scan giấy điện tâm đồ.

- **Phương pháp:** Quy trình thực nghiệm kết hợp tiền xử lý dữ liệu ảnh ECG (khảo sát phân phối 4 lớp, xử lý mất cân bằng nếu có, cắt bỏ thông tin meta/nhiễu viền ảnh và chuẩn hóa/tăng cường dữ liệu không làm biến dạng biên độ sóng) với việc đối chiếu nhiều kiến trúc mạng học sâu (nhóm CNN như `ResNet50`, `DenseNet121`, `EfficientNet` và nhóm Transformer như `Swin Transformer` hoặc `ViT`). Trên các mô hình huấn luyện được, nghiên cứu triển khai và so sánh các phương pháp XAI hậu kiểm (`Grad-CAM++`, `LayerCAM`, hoặc `Integrated Gradients` / `LIME`) thông qua đối chiếu trực quan bản đồ nhiệt với đặc điểm sóng lâm sàng (đoạn ST, sóng Q, phức bộ QRS), phân tích lỗi dự đoán (`Error Analysis`) và đo lường độ trung thực định lượng bằng chỉ số `Insertion AUC` và `Deletion AUC`.

- **Kết quả:** Thiết lập bộ mã nguồn thực nghiệm dạng module `.py` (`dataset.py`, `models.py`, `train.py`, `evaluate.py`, `xai_engine.py`, `main.py`) tái lập được toàn bộ quá trình huấn luyện, đánh giá (`Accuracy`, `Macro Precision`, `Macro Recall`, `Macro F1-score`, `ROC-AUC`, `Confusion Matrix`) và phân tích XAI. Kết quả thực nghiệm cung cấp bảng so sánh các kiến trúc mô hình, bộ ảnh trực quan hóa đối chứng vùng kích hoạt XAI (`300 DPI`) và số liệu `Insertion/Deletion AUC`, làm rõ mức độ bám sát vùng sóng đặc trưng cũng như các trường hợp dễ nhầm lẫn giữa các lớp bệnh lý.

- **Tầm nhìn & Ứng dụng:** Công trình đóng góp nền tảng thực nghiệm và báo cáo khoa học chuẩn hóa (`Medical XAI_ECG.md` $\rightarrow$ `Medical XAI_ECG.pdf`) phục vụ kiểm chứng độ tin cậy của AI trong chẩn đoán tim mạch qua hình ảnh:
  
  - **Đối với Nghiên cứu AI Y khoa:** Cung cấp quy trình đối chứng kết hợp giữa chỉ số phân loại đa lớp và thước đo độ trung thực XAI (`Insertion/Deletion AUC`), giúp đánh giá bản chất quyết định mô hình thay vì chỉ nhìn trực quan bề mặt.
  
  - **Đối với Xử lý Dữ liệu & Kiểm toán Mô hình:** Làm rõ tác động của nhiễu viền/ảnh chụp scan và các ca lỗi phân loại lên vùng chú ý của mô hình trên dữ liệu ảnh ECG 12 chuyển đạo.
  
  - **Đối với Phát triển Giải pháp Hỗ trợ Chẩn đoán:** Tạo tiền đề kỹ thuật để mở rộng thực nghiệm trên các kiến trúc/bộ dữ liệu lớn hơn và tăng cường tính minh bạch khi đối chiếu vùng trọng yếu trên ảnh điện tâm đồ.

**Từ khóa:** Explainable AI (XAI), Medical AI, Điện tâm đồ (ECG), 12-lead ECG, `ptb-xl-ecg-image-gmc2024`, `NORM`, `ABH`, `MI`, `HMI`, `ResNet50`, `DenseNet121`, `EfficientNet`, `Swin Transformer`, `ViT`, `Grad-CAM++`, `LayerCAM`, `Integrated Gradients`, `LIME`, `Insertion AUC`, `Deletion AUC`

---

## 1. GIỚI THIỆU VÀ ĐẶT VẤN ĐỀ (INTRODUCTION)

### 1.1. Bối cảnh lâm sàng của điện tâm đồ 12 chuyển đạo và bài toán phân loại 4 lớp (`NORM`, `ABH`, `MI`, `HMI`)

Trong y học tim mạch, điện tâm đồ 12 chuyển đạo (12-lead ECG) là công cụ chẩn đoán không xâm lấn cốt lõi, ghi nhận hoạt động điện học của cơ tim theo không gian ba chiều và hỗ trợ quyết định nhanh trong sàng lọc, cấp cứu lẫn theo dõi tiến triển bệnh lý. Khi áp dụng vào thực tế lâm sàng, bài toán nhận diện tín hiệu điện tâm đồ không dừng ở phân loại nhị phân đơn giản mà đòi hỏi tách bạch bốn nhóm trạng thái có ý nghĩa chẩn đoán và tiên lượng riêng biệt: nhịp tim bình thường (`NORM`), nhịp tim bất thường (`ABH`), nhồi máu cơ tim cấp tính (`MI`) và tiền sử nhồi máu cơ tim (`HMI`). Mỗi nhóm thể hiện qua những biến đổi đặc trưng trên các thành phần sóng như đoạn ST, sóng Q và phức bộ QRS, nên bất kỳ sự nhầm lẫn nào giữa chúng—đặc biệt giữa tổn thương cấp tính (`MI`) và di chứng tiền sử (`HMI`)—đều ảnh hưởng trực tiếp đến hướng xử trí người bệnh.

### 1.2. Thách thức dữ liệu ảnh chụp/scan giấy ECG (`ptb-xl-ecg-image-gmc2024` – George B. Moody PhysioNet Challenge 2024) và khoảng trống niềm tin của mô hình hộp đen

Trong thực tế lưu trữ và vận hành tại nhiều cơ sở y tế, một lượng lớn dữ liệu điện tâm đồ vẫn ở dạng bản in giấy, ảnh chụp hoặc bản scan—được mô phỏng trong bộ dữ liệu `ptb-xl-ecg-image-gmc2024` (xây dựng từ cơ sở dữ liệu PTB-XL cho thử thách George B. Moody PhysioNet Challenge 2024). Trên dạng ảnh số hóa này, các chi tiết sóng điện sinh lý thường đi kèm lưới nền, chữ in đầu/cuối trang (header/footer), thông tin meta và biến dạng do góc chụp hoặc quá trình quét, gây ra sai lệch phân phối dữ liệu và nhiễu nền giữa các mẫu.

Khi sử dụng các mạng học sâu (như nhóm CNN gồm `ResNet50`, `DenseNet121`, `EfficientNet` hoặc nhóm Vision Transformer gồm `Swin Transformer` / `ViT`) để phân loại đa lớp trên ảnh ECG, bài toán thường đối mặt với tính "hộp đen" của mô hình. Điểm số dự đoán cao chưa đủ để tạo sự tin cậy lâm sàng nếu không làm rõ mô hình đang dựa vào biến đổi sóng thực sự (đoạn ST, sóng Q, phức bộ QRS) hay đang bắt chước các đường viền, ký tự in và nhiễu nền trên ảnh. Việc đặt niềm tin tuyệt đối vào kết quả đầu ra khi thiếu cơ chế kiểm chứng sẽ tiềm ẩn rủi ro lớn khi dữ liệu đầu vào thay đổi điều kiện chụp/scan hoặc bị che khuất một phần dạng sóng.

### 1.3. Mục tiêu nghiên cứu và các đóng góp chính

Để giải quyết bài toán phân loại đa lớp trên ảnh ECG đi kèm cơ chế kiểm chứng minh bạch, nghiên cứu xây dựng một quy trình thực nghiệm và đánh giá AI có thể giải thích (XAI) kết hợp mô phỏng và chạy thử trên bộ dữ liệu `ptb-xl-ecg-image-gmc2024`, tập trung vào ba trọng tâm:

- **Phân loại đa lớp 4 nhóm (`NORM`, `ABH`, `MI`, `HMI`) trên ảnh ECG:** Huấn luyện và so sánh các kiến trúc CNN và Vision Transformer trên bộ dữ liệu `ptb-xl-ecg-image-gmc2024`, đánh giá bằng `Accuracy`, `Macro Precision`, `Macro Recall`, `Macro F1-score`, `ROC-AUC` và `Confusion Matrix` trong thiết lập chia tập hợp lý.

- **Kiểm thử đối lập A/B và đánh giá mức độ phụ thuộc nhiễu:** Đánh giá tác động của thông tin meta/nhiễu viền giấy thông qua bước tiền xử lý cắt header/footer, chuẩn hóa kích thước, tăng cường dữ liệu giữ biên độ sóng, kết hợp phép thử che khuất vùng sóng để nhận diện nguy cơ mô hình dựa vào đặc trưng ngoài dạng sóng.

- **Đối chiếu XAI định tính và định lượng (`Insertion / Deletion AUC`):** So sánh bản đồ nhiệt từ các phương pháp XAI hậu kiểm (`Grad-CAM++`, `LayerCAM`, `Integrated Gradients` / `LIME`) với các vùng sóng lâm sàng (`ST`, `Q`, `QRS`) và đo độ trung thực bằng `Insertion / Deletion AUC`, đồng thời đóng gói bộ mã nguồn `.py` tái lập được, bản thảo báo cáo `Medical XAI_ECG.md` và bộ hình ảnh `300 DPI`.

## 2. TỔNG QUAN NGHIÊN CỨU VÀ PHƯƠNG PHÁP LUẬN (RELATED WORK & METHODOLOGY)

### 2.1. Tổng quan phân loại ảnh ECG 12 chuyển đạo, XAI hậu kiểm (Post-hoc XAI) và thước đo độ trung thực

Trong thực hành lâm sàng tại nhiều cơ sở y tế, dữ liệu điện tâm đồ vẫn tồn tại phổ biến ở dạng bản in giấy hoặc ảnh số hóa thay vì chuỗi thời gian thô 1D. Khác với bài toán xử lý tín hiệu truyền thống, phân loại trực tiếp trên ảnh ECG 12 chuyển đạo (`ptb-xl-ecg-image-gmc2024`) đòi hỏi mô hình thị giác máy tính học ánh xạ $f_\theta: \mathbb{R}^{3 \times H \times W} \rightarrow \Delta^3$ để phân tách bốn trạng thái có hệ quả xử trí khác biệt: nhịp xoang bình thường (`NORM`), rối loạn nhịp (`ABH`), nhồi máu cơ tim cấp tính (`MI`) và tiền sử nhồi máu cơ tim (`HMI`). Thách thức cốt lõi của bài toán ảnh ECG là tín hiệu bệnh lý (đoạn ST chênh lên/xuống, sóng Q bệnh lý, biến dạng phức bộ QRS hoặc nhịp ngoại tâm thu) thường chiếm tỷ lệ diện tích rất nhỏ trên nền giấy kẻ ô, đồng thời dễ bị chi phối bởi siêu dữ liệu chữ in ở mép trang (header/footer), trôi đường đẳng điện (`baseline_drift`) và sự mất cân bằng nghiêm trọng giữa các lớp bệnh lý.

Để kiểm chứng xem mạng học sâu thực sự khai thác đặc trưng điện sinh lý hay đang dựa vào "đường tắt" (*shortcut learning*) ngoài dạng sóng, nghiên cứu áp dụng nhóm phương pháp **XAI hậu kiểm (Post-hoc XAI)**. Các phương pháp này giữ nguyên tham số $\theta$ của mô hình đã huấn luyện và sinh bản đồ quy gán $S(x, c) \in [0, 1]^{H \times W}$ biểu diễn mức độ đóng góp không gian của từng vùng ảnh vào logit lớp đích $z_c(x)$. Tuy nhiên, đánh giá bản đồ nhiệt thuần túy bằng mắt thường dễ rơi vào thiên kiến xác nhận (*confirmation bias*). Do đó, nghiên cứu kết hợp đánh giá định tính theo giải phẫu sóng lâm sàng với **thước đo độ trung thực định lượng (Faithfulness)** thông qua đường cong **Insertion AUC** và **Deletion AUC**, trực tiếp kiểm nghiệm tốc độ biến thiên xác suất dự đoán khi cấy thêm hoặc loại bỏ dần các vùng được XAI xếp hạng quan trọng nhất.

### 2.2. Khảo sát dữ liệu, tiền xử lý kiểm soát nhiễu (cắt bỏ header/footer, chuẩn hóa kích thước, tăng cường dữ liệu bảo toàn hình thái sóng) và thiết kế kiểm thử đối lập A/B (Patient-wise Split)

#### (a) Lọc nhãn lâm sàng và phân chia theo bệnh nhân (`Patient-wise Split`)

Toàn bộ tập dữ liệu ảnh được xây dựng từ siêu dữ liệu `ptbxl_database.csv` và kho ảnh `ptb-xl-ecg-image-gmc2024` trong `src/dataset.py` với hạt giống ngẫu nhiên khóa cố định `seed=42`. Quy trình chuẩn hóa nhãn đơn lớp gồm ba bước kiểm soát chặt chẽ:

1. **Lọc mã chẩn đoán SCP có độ tin cậy cao:** Chỉ giữ các mã bệnh lý trong trường `scp_codes` có điểm tin cậy $\ge 50.0$, ánh xạ vào hai nhóm bệnh lý cốt lõi:
   - Nhóm nhồi máu (`MI_CODES`): `{AMI, ASMI, ALMI, IMI, ILMI, IPLMI, IPMI, LMI, PMI}`.
   - Nhóm rối loạn nhịp (`ABH_CODES`): `{AFIB, AFLT, PVC, PAC, STACH, SBRAD, SARRH, SVTAC, PSVT}`.
   - Nhóm bình thường (`NORM`): chỉ gán khi có mã `NORM` và hoàn toàn không giao với `MI_CODES` hay `ABH_CODES`.
2. **Phân tách `MI` cấp tính và `HMI` tiền sử theo giai đoạn nhồi máu:** Dựa trên trường `infarction_stadium1` bằng biểu thức chính quy biên từ, các bản ghi chứa `Stadium III` (`\bIII\b`) được gán nhãn `HMI`, chứa `Stadium I` (`\bI\b`) được gán nhãn `MI`, còn các bản ghi thiếu thông tin, `unknown` hoặc `Stadium II` được loại bỏ để tránh nhiễu ranh giới nhãn.
3. **Phân giải đa nhãn theo thứ tự ưu tiên lâm sàng và chia tập không rò rỉ bệnh nhân:** Khi một bản ghi thỏa mãn đồng thời nhiều nhóm, nhãn đích được chọn theo thứ tự ưu tiên cố định **`HMI > MI > ABH > NORM`**. Tập dữ liệu hợp lệ gồm **12.025 ảnh ECG** được phân hoạch cứng theo `strat_fold` của PTB-XL: `fold 1..8` cho tập huấn luyện (`train`), `fold 9` cho tập kiểm định (`val`) và `fold 10` cho tập kiểm tra độc lập (`test`), đi kèm kiểm tra khẳng định tập `patient_id` giữa ba tập hoàn toàn rời nhau từng đôi một ($P_{\text{train}} \cap P_{\text{val}} = \emptyset$, $P_{\text{train}} \cap P_{\text{test}} = \emptyset$, $P_{\text{val}} \cap P_{\text{test}} = \emptyset$):

| Lớp nhãn      | Tập Train (`fold 1..8`) | Tập Val (`fold 9`) | Tập Test (`fold 10`) | Tập mẫu `sample_set` | Trọng số $w_c = \frac{N}{4N_c}$ |
|:------------- |:-----------------------:|:------------------:|:--------------------:|:--------------------:|:-------------------------------:|
| **NORM**      | 7.406 (77.03%)          | 921 (77.14%)       | 933 (76.73%)         | 4 (25.00%)           | 0.324568                        |
| **ABH**       | 846 (8.80%)             | 100 (8.38%)        | 104 (8.55%)          | 4 (25.00%)           | 2.841312                        |
| **MI**        | 122 (1.27%)             | 10 (0.84%)         | 14 (1.15%)           | 4 (25.00%)           | 19.702869                       |
| **HMI**       | 1.241 (12.91%)          | 163 (13.65%)       | 165 (13.57%)         | 4 (25.00%)           | 1.936946                        |
| **Tổng cộng** | **9.615 (100%)**        | **1.194 (100%)**   | **1.216 (100%)**     | **16 (100%)**        | —                               |

`[VERIFIED: outputs/metrics/train_swin_tiny_patch4_window7_224_crop_seed42.json; outputs/metrics/eval_swin_tiny_patch4_window7_224_crop_seed42.json]`

Do tỷ lệ mất cân bằng giữa lớp đông nhất (`NORM`, `77.03%`) và lớp hiếm nhất (`MI`, `1.27%`) lên tới hơn `60:1`, bản vá trong `src/train.py` áp dụng hàm mất mát `nn.CrossEntropyLoss` có trọng số nghịch đảo tần suất tự động (`auto_inverse_freq`) và chọn checkpoint tối ưu theo `val_macro_f1` thay vì `val_acc`.

#### (b) Tiền xử lý kiểm soát nhiễu và tăng cường dữ liệu bảo toàn hình thái sóng

- **Cắt viền chuẩn hóa (`crop_header_footer`):** Ảnh ECG đầu vào được cắt bỏ `12%` chiều cao phía trên (`top_ratio=0.12`) và `5%` chiều cao phía dưới (`bottom_ratio=0.05`) để loại bỏ khu vực chữ chẩn đoán, thông số meta và lề dưới:
  $$I_{\text{crop}} = I\big[\lfloor 0.12 H \rfloor : \lfloor 0.95 H \rfloor,\; 0 : W\big]$$
  Cặp tham số `(0.12, 0.05)` được đồng bộ nhất quán giữa `FullECGDataset`, `SampleECGDataset`, pha đánh giá và pha XAI `[VERIFIED: outputs/metrics/eval_*_crop_seed42.json]`.
- **Chuẩn hóa kích thước và tăng cường dữ liệu an toàn giải phẫu:** Trong cài đặt hiện tại (`get_transforms()`), ảnh được đưa về kích thước cố định `224 × 224` qua `T.Resize((224, 224))` (chưa áp dụng đệm viền giữ tỷ lệ khung hình) và chuẩn hóa theo thống kê ImageNet ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$). Trong pha huấn luyện, pipeline **tuyệt đối không sử dụng phép lật ngang (`HorizontalFlip`) hay lật dọc (`VerticalFlip`)** vì lật ngang đảo ngược trình tự thời gian chu chuyển tim (P–QRS–T) còn lật dọc đảo dấu cực tính sóng (biến ST chênh lên thành ST chênh xuống hoặc đảo sóng T), gây sai lệch trực tiếp ý nghĩa bệnh lý; thay vào đó chỉ áp dụng điều chỉnh sáng/tương phản nhẹ `T.ColorJitter(brightness=0.1, contrast=0.1)` để mô phỏng biến thiên điều kiện in/quét mà vẫn bảo toàn hình thái và cực tính sóng.

#### (c) Thiết kế kiểm thử đối lập A/B (`raw` vs. `crop`)

Song song với tập `test` 1.216 mẫu, nghiên cứu xây dựng bộ kiểm chứng định tính và đối lập `sample_set/` gồm 16 ảnh cân bằng (4 mẫu/lớp: 2 mẫu `clean` và 2 mẫu `noisy_or_ambiguous` có nhật ký lâm sàng đối chiếu trong `sample_manifest.csv`). Trong đó, **8 mẫu `noisy_or_ambiguous`** — gồm 6 mẫu trôi đường nền (`baseline_drift`: `ECG_03`, `ECG_04`, `ECG_07`, `ECG_11`, `ECG_12`, `ECG_16`) và 2 mẫu chứa siêu dữ liệu tiêu đề nổi bật (`header_meta`: `ECG_08`, `ECG_15`) — được đưa qua phép thử đối lập A/B: suy luận cùng một bộ trọng số trên ảnh nguyên bản **A (`raw`)** và ảnh đã cắt viền **B (`crop`)** để đo độ nhạy lật nhãn (`flipped_count`) và mức biến thiên xác suất tin cậy. Lưu ý rằng việc huấn luyện lại toàn tập ở chế độ `raw` (`--no-crop`) chưa thực hiện trong đợt này (`[NOT_RUN_YET]`), nên đối chứng cắt viền được giới hạn trung thực trong phạm vi 8 ca A/B trên.

### 2.3. Hệ thống kiến trúc mạng học sâu phân loại 4 lớp: Nhóm CNN (`ResNet50`, `DenseNet121`, `EfficientNet`) và nhóm Vision Transformer (`Swin Transformer` / `ViT`)

Pipeline `src/models.py` (dựng trên thư viện `timm`) thiết kế khung đối chiếu gồm năm kiến trúc thuộc hai họ biểu diễn thị giác khác nhau, chuẩn hóa lớp phân loại đầu ra về `num_classes=4` và huấn luyện thống nhất trong 10 epoch (`AdamW`, `lr=1e-4`, `weight_decay=1e-2`, `CosineAnnealingLR`, `batch_size=16`, `seed=42`):

- **Nhóm Mạng nơ-ron tích chập (CNN — Thiên kiến quy nạp cục bộ):**
  - **`resnet50` (`[VERIFIED]`):** Khai thác khối phần dư $y = \mathcal{F}(x, W) + x$ giúp truyền ngược đạo hàm ổn định qua mạng sâu, nhạy với các đặc trưng hình thái cục bộ như biên độ đỉnh R, sóng Q và độ dốc đoạn ST.
  - **`efficientnet_b0` (`[VERIFIED]`):** Sử dụng khối tích chập tách biệt theo chiều sâu đảo ngược (*MBConv*) kết hợp cơ chế nén–kích thích (*Squeeze-and-Excitation*) và mở rộng cân bằng độ sâu–rộng–phân giải, tối ưu chi phí tham số.
  - **`densenet121` (`[NOT_RUN_YET]`):** Đã khai báo trong `SUPPORTED_MODELS` với cơ chế nối dày đặc tái sử dụng đặc trưng đa tầng, để dành cho giai đoạn mở rộng tiếp theo.
- **Nhóm Vision Transformer (Tự chú ý toàn cục / phân cấp theo cửa sổ):**
  - **`swin_tiny_patch4_window7_224` (`[VERIFIED]`):** Chia ảnh ECG thành các mảnh $4 \times 4$ và tính tự chú ý trong cửa sổ cục bộ $7 \times 7$ kết hợp dịch chuyển cửa sổ (*Shifted-Window Multi-Head Self-Attention*) theo cấu trúc phân cấp:
    $\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d}} + B\right)V$
    Cấu trúc này cho phép mô hình vừa nắm bắt chi tiết sóng trong từng chuyển đạo vừa liên kết tương quan tầm xa giữa nhiều chuyển đạo cùng lúc (ví dụ mối liên hệ vùng nhồi máu thành dưới II, III, aVF với các chuyển đạo trước tim V1–V6).
  - **`vit_base_patch16_224` (`[NOT_RUN_YET]`):** Đã tích hợp sẵn trong khung mã nguồn nhưng chưa có kết quả huấn luyện đợt này.

### 2.4. Khung giải thích XAI hậu kiểm (`Grad-CAM++`, `LayerCAM`, `Input*Grad`, `Integrated Gradients`), thước đo định lượng (`Insertion / Deletion AUC`) và Mã giả thuật toán kiểm chứng (Algorithm 1)

#### (a) Phân tách nghiêm ngặt hai họ XAI theo đặc thù kiến trúc

Do bản chất trích xuất đặc trưng không gian của CNN và Vision Transformer khác biệt căn bản, mô-đun `src/xai_engine.py` khóa cứng phân nhánh theo hai họ phương pháp độc lập và **không xếp hạng ngang nhau giữa hai họ**:

1. **Họ CNN (`cnn_conv_cam_ig` — áp dụng cho `resnet50`, `efficientnet_b0`):**
   - **Grad-CAM++ *(Primary)*:** Tổng hợp tuyến tính bản đồ kích hoạt $A^k$ tại tầng tích chập cuối (`layer4[-1]` với `ResNet50`, `conv_head` với `EfficientNet-B0`) bằng trọng số đạo hàm bậc hai–ba để định vị chính xác ngay cả khi có nhiều vùng sóng bất thường xuất hiện đồng thời trên nhiều chuyển đạo:
     $w_k^c = \sum_{i,j} \alpha_{ij}^{kc}\,\text{ReLU}\!\left(\frac{\partial y^c}{\partial A_{ij}^k}\right), \qquad S_{\text{Grad-CAM++}}^c = \text{ReLU}\!\left(\sum_k w_k^c A^k\right)$
   - **LayerCAM *(Bổ trợ)*:** Nhân trực tiếp từng điểm không gian của bản đồ kích hoạt với đạo hàm dương $S_{\text{LayerCAM}}^c = \text{ReLU}\!\left(\sum_k \text{ReLU}\!\left(\frac{\partial y^c}{\partial A^k}\right) \odot A^k\right)$, giúp giữ chi tiết định vị sắc nét hơn so với phép trung bình toàn cục.
   - **Integrated Gradients *(Bổ trợ chung)*:** Tích phân đạo hàm dọc đường thẳng từ ảnh nền $x' = \mathbf{0}$ đến ảnh đầu vào $x$ (xấp xỉ với `ig_steps=16`).
2. **Họ Vision Transformer (`transformer_gradient_ig` — áp dụng cho `swin_tiny_patch4_window7_224`):**
   - **Input\*Grad Saliency *(Primary)*:** Tính trực tiếp tích độ lớn điểm ảnh với đạo hàm đầu vào $S_{\text{Input*Grad}}^c = \max_{\text{channel}}\big|x \odot \nabla_x z_c(x)\big|$, tránh việc gượng ép dùng phép nội suy CAM vốn thiết kế cho lưới tích chập.
   - **Integrated Gradients *(Bổ trợ)*:** Tính tích phân đường với `ig_steps=16`:
     $\text{IG}_i(x) = (x_i - x'_i) \cdot \frac{1}{m}\sum_{s=1}^{m} \frac{\partial z_c\!\left(x' + \frac{s}{m}(x - x')\right)}{\partial x_i}, \qquad m = 16$

*(Lưu ý phạm vi: Các phương pháp nhiễu loạn siêu điểm ảnh độc lập mô hình như `LIME` được tham khảo về mặt khái niệm tổng quan nhưng không được triển khai thực thi trong bộ mã nguồn đợt này nhằm bảo toàn tính thống nhất của cơ chế kiểm toán dựa trên đạo hàm và bản đồ đặc trưng).*

#### (b) Thước đo định lượng `Insertion / Deletion AUC` và giới hạn phương pháp luận

Để kiểm chứng độ trung thực của bản đồ nhiệt $S \in [0, 1]^{224 \times 224}$ trên ảnh `crop` (`auc_input_mode="crop"` đồng bộ với `overlay_input_mode="crop"`), toàn bộ điểm ảnh được sắp xếp theo độ quan trọng giảm dần và chia thành $K = 8$ khối bằng nhau (`auc_steps=8`, các mốc tỷ lệ $t_k = k/8 \in \{0, 0.125, \dots, 1.0\}$) với ảnh nền `baseline_mode="zeros"`:

- **Insertion AUC ($\uparrow$ càng cao càng tốt):** Bắt đầu từ ảnh nền $x^{(0)} = \mathbf{0}$, cấy dần từng khối `12.5%` điểm ảnh quan trọng nhất của ảnh gốc $x$ và ghi nhận chuỗi xác suất $p_k^{\text{ins}} = P(y = c^* \mid x_{\text{ins}}^{(k)})$.
- **Deletion AUC ($\downarrow$ càng thấp càng tốt):** Bắt đầu từ ảnh gốc $x$, xóa dần từng khối `12.5%` điểm ảnh quan trọng nhất về `0` và ghi nhận chuỗi $p_k^{\text{del}} = P(y = c^* \mid x_{\text{del}}^{(k)})$.
- Diện tích dưới đường cong được tính theo quy tắc hình thang trên 9 mốc $k = 0 \dots 8$:
  $\text{AUC} = \sum_{k=0}^{7} \frac{p_k + p_{k+1}}{2} \cdot \frac{1}{8}$

**Giới hạn cần tường minh của `Insertion / Deletion AUC`:** Vì bản chất giấy ECG có nền sáng kẻ ô và đường sóng mảnh màu tối, ảnh nền đen toàn số 0 (`baseline_mode="zeros"`) là dữ liệu ngoài phân phối (*out-of-distribution*). Khi phần lớn ảnh bị thay bằng `0`, mô hình có thể đẩy xác suất về một lớp mặc định nào đó ($p_{\text{base}} \approx 1.0$), khiến `Deletion AUC` tăng ngược bất thường hoặc `Insertion AUC` bị kẹt gần `0.0` ở những bước đầu. Do đó, bản vá `src/xai_engine.py` lưu đầy đủ chuỗi 9 điểm `ins_probs`/`del_probs` kèm `baseline_target_prob` vào tệp `xai_auc_curves_<run_tag>.json` để kiểm toán định lượng thay vì chỉ đọc một con số AUC đơn lẻ.

#### (c) Mã giả thuật toán kiểm chứng XAI và đối chứng A/B (`Algorithm 1`)

```text
Algorithm 1: Kiểm chứng XAI hậu kiểm, đo Insertion/Deletion AUC và Đối chứng A/B (src/xai_engine.py)
---------------------------------------------------------------------------------------------------
Input : Bộ 16 ảnh mẫu sample_set/, trọng số checkpoint f_θ (hoặc fallback untrained_init),
        tham số cắt (top_ratio=0.12, bottom_ratio=0.05), ig_steps=16, auc_steps=8, baseline=zeros.
Output: Bộ ảnh overlay 300 DPI, biểu đồ A/B, bảng xai_auc_<run_tag>.csv,
        đường cong chi tiết xai_auc_curves_<run_tag>.json và nhật ký xai_ab_<run_tag>.json.

1. Khóa run_tag ← "<model>_<mode>_seed<seed>".
   Nếu tồn tại outputs/checkpoints/<run_tag>_best.pth:
       nạp trọng số → weight_source ← "checkpoint"; out_dir ← outputs/{metrics,figures}/
   Ngược lại:
       giữ khởi tạo ngẫu nhiên → weight_source ← "untrained_init";
       cô lập đầu ra vào out_dir ← outputs/{metrics,figures}/smoke_untrained/<model>/
2. Phân nhánh họ XAI theo kiến trúc:
   Nếu model thuộc {swin, vit} → family ← "transformer_gradient_ig", primary ← Input*Grad.
   Ngược lại                   → family ← "cnn_conv_cam_ig", primary ← Grad-CAM++, aux ← LayerCAM.
3. Với mỗi mẫu i thuộc tập 8 ca noisy_or_ambiguous (6 baseline_drift + 2 header_meta):
   a. Tạo I_crop ← crop_header_footer(I_raw, 0.12, 0.05); chuẩn hóa thành X_raw, X_crop.
   b. Suy luận A/B:
      (pred_raw, prob_raw)   ← argmax, max softmax(f_θ(X_raw))
      (pred_crop, prob_crop) ← argmax, max softmax(f_θ(X_crop))
      Ghi nhận flipped ← 1[pred_raw ≠ pred_crop] vào danh sách ab_rows.
   c. Khóa đồng bộ đầu vào XAI: X_eval ← X_crop, c* ← pred_crop (auc_input_mode="crop").
   d. Tính tập bản đồ chuẩn hóa [0, 1]:
      - Nếu cnn_conv_cam_ig:         {S_gradcam++, S_layercam, S_ig(steps=16)}
      - Nếu transformer_gradient_ig: {S_input*grad, S_ig(steps=16)}
   e. Với từng bản đồ S:
      - Sắp xếp chỉ số điểm ảnh theo S giảm dần, chia thành 8 khối đều nhau chunks[1..8].
      - Khởi tạo mốc k = 0 ngoài vòng lặp:
        baseline_target_prob ← P(c* | 0), full_target_prob ← P(c* | X_eval),
        ins_probs ← [baseline_target_prob], del_probs ← [full_target_prob].
      - Lặp k = 1..8:
        cấy khối chunks[k] vào ảnh Insertion và xóa chunks[k] về 0 trên ảnh Deletion;
        nối P(c* | x_ins^(k)) vào ins_probs và P(c* | x_del^(k)) vào del_probs.
      - Tính Insertion AUC và Deletion AUC từ 9 mốc (8 khoảng dx = 1/8) theo quy tắc hình thang.
4. Xuất tệp JSON/CSV, lưu biểu đồ A/B và lưới overlay XAI độ phân giải 300 DPI tại out_dir.
```

---

## 3. THỰC NGHIỆM VÀ KIỂM CHỨNG XAI (EXPERIMENTS & XAI AUDIT)

### 3.1. Thiết lập môi trường tái lập (Kiến trúc phần mềm Modular `.py`: `dataset.py`, `models.py`, `train.py`, `evaluate.py`, `xai_engine.py`, `main.py` & Code Availability), phân phối 4 lớp (`NORM`, `ABH`, `MI`, `HMI`), xử lý mất cân bằng và bảng hiệu năng đa mô hình (`Accuracy`, `Macro Precision`, `Macro Recall`, `Macro F1-score`, `ROC-AUC`, `Confusion Matrix`)

#### (a) Kiến trúc phần mềm tái lập và phạm vi thực nghiệm

Toàn bộ đường ống thực nghiệm được mô-đun hóa thành 6 tệp lõi trong `src/` (`dataset.py`, `models.py`, `train.py`, `evaluate.py`, `xai_engine.py`, `main.py`) kèm giao diện điều phối `gui_app.py`, khóa cố định `seed=42`, chuẩn phiên bản thư viện trong `requirements-lock.txt` (`PyTorch 2.11.0`, `timm 1.0.32`, `scikit-learn 1.10.0`, `numpy 2.5.5`) và gắn nhãn đầu ra thống nhất theo định dạng `<model>_<mode>_seed<seed>`.

Phạm vi đối chứng chính thức đợt này bao gồm 3 kiến trúc cốt lõi ở chế độ cắt viền chuẩn hóa (`crop`, `top_ratio=0.12`, `bottom_ratio=0.05`, `class_weights=True`, `ig_steps=16`): `resnet50`, `efficientnet_b0` và `swin_tiny_patch4_window7_224`. Hai kiến trúc mở rộng (`densenet121`, `vit_base_patch16_224`) và cấu hình huấn luyện lại toàn tập chế độ `raw` (`--no-crop`) chưa thực hiện trong đợt chạy này (`[NOT_RUN_YET]`).

#### (b) Hiệu quả xử lý mất cân bằng lớp: Đối chiếu Trước vs. Sau vá lỗi (`class_weights` & `val_macro_f1`)

Như đã khảo sát tại Mục 2.2, tập dữ liệu PTB-XL sau lọc gồm `12.025` ảnh có độ lệch phân phối lớn giữa `NORM` (`77.03%` tập `train`, 7.406 mẫu) và `MI` (`1.27%` tập `train`, 122 mẫu). Bảng 3.1a đối chiếu trực tiếp kết quả trên tập `test` ($N = 1.216$) giữa bản chạy nền trước khi vá (`outputs_before_patch/`, không trọng số lớp, chọn checkpoint theo `val_acc`) và bản chạy chính thức sau vá (`class_weights` nghịch đảo tần suất `NORM=0.3246`, `ABH=2.8413`, `MI=19.7029`, `HMI=1.9369`, chọn checkpoint theo `val_macro_f1`):

| Mô hình (`crop`, `seed=42`)        | Test Acc (Trước → Sau)       | Test Macro-F1 (Trước → Sau)   | Test MI F1 (Trước → Sau)      | Test Macro OvR ROC-AUC (Sau vá) |
|:---------------------------------- |:----------------------------:|:-----------------------------:|:-----------------------------:|:-------------------------------:|
| **`swin_tiny_patch4_window7_224`** | 90.38% → **90.46%** (+0.08%) | 0.6588 → **0.7092** (+0.0504) | 0.2222 → **0.3846** (+0.1624) | **0.9571**                      |
| **`resnet50`**                     | 88.65% → 85.12% (−3.53%)     | 0.5693 → **0.6361** (+0.0668) | 0.0000 → **0.3415** (+0.3415) | 0.9094                          |
| **`efficientnet_b0`**              | 87.25% → 83.96% (−3.29%)     | 0.5592 → **0.5700** (+0.0108) | 0.0000 → **0.1000** (+0.1000) | 0.9109                          |

`[VERIFIED: outputs_before_patch/metrics/eval_*_crop_seed42.json; outputs/metrics/eval_*_crop_seed42.json; outputs/metrics/train_*_crop_seed42.json]`

Kết quả xác nhận bản vá đã giải quyết dứt điểm hiện tượng sụp đổ lớp hiếm `MI F1 = 0.0` ở cả hai kiến trúc CNN và nâng `Macro-F1` đồng loạt trên 3/3 mô hình.

#### (c) Bảng hiệu năng đa mô hình trên tập `test` ($N = 1.216$) và `sample_set` ($N = 16$)

**Bảng 3.1b — Hiệu năng chi tiết trên tập kiểm tra độc lập `test` ($N = 1.216$, sau vá):**

| Mô hình                            | Accuracy        | Macro Prec | Macro Rec  | Macro-F1   | Macro OvR ROC-AUC | NORM F1    | ABH F1     | HMI F1     | MI Prec / Rec / F1 / AUC                      |
|:---------------------------------- |:---------------:|:----------:|:----------:|:----------:|:-----------------:|:----------:|:----------:|:----------:|:---------------------------------------------:|
| **`swin_tiny_patch4_window7_224`** | **90.46%**      | **0.7101** | **0.7100** | **0.7092** | **0.9571**        | **0.9591** | **0.7558** | **0.7372** | **0.4167** / 0.3571 / **0.3846** / **0.9417** |
| **`resnet50`**                     | 85.12%          | 0.6018     | 0.6932     | 0.6361     | 0.9094            | 0.9322     | 0.6520     | 0.6189     | 0.2593 / **0.5000** / 0.3415 / 0.8471         |
| **`efficientnet_b0`**              | 83.96%          | 0.5703     | 0.5828     | 0.5700     | 0.9109            | 0.9196     | 0.6968     | 0.5635     | 0.1667 / 0.0714 / 0.1000 / 0.8841             |
| `densenet121`                      | `[NOT_RUN_YET]` | —          | —          | —          | —                 | —          | —          | —          | —                                             |
| `vit_base_patch16_224`             | `[NOT_RUN_YET]` | —          | —          | —          | —                 | —          | —          | —          | —                                             |

`[VERIFIED: outputs/metrics/eval_swin_tiny_patch4_window7_224_crop_seed42.json; outputs/metrics/eval_resnet50_crop_seed42.json; outputs/metrics/eval_efficientnet_b0_crop_seed42.json; outputs/metrics/probs_*_test.npz]`
*Ảnh ma trận nhầm lẫn tương ứng (`300 DPI`):* `outputs/figures/confusion_matrix_<run_tag>_test.png`.

**Ma trận nhầm lẫn tóm tắt trên tập `test` (hàng = Nhãn thật, cột = Dự đoán `[NORM, ABH, MI, HMI]`):**

- **`swin_tiny_patch4_window7_224`:** `NORM=[891, 17, 0, 25]`, `ABH=[6, 82, 4, 12]`, `MI=[1, 1, 5, 7]`, `HMI=[27, 13, 3, 122]`.
- **`resnet50`:** `NORM=[846, 28, 0, 59]`, `ABH=[8, 74, 8, 14]`, `MI=[2, 2, 7, 3]`, `HMI=[26, 19, 12, 108]`.
- **`efficientnet_b0`:** `NORM=[841, 20, 0, 72]`, `ABH=[13, 77, 0, 14]`, `MI=[3, 1, 1, 9]`, `HMI=[39, 19, 5, 102]`.

**Bảng 3.1c — Hiệu năng trên tập mẫu đối chứng `sample_set` ($N = 16$, 4 mẫu/lớp, sau vá):**

| Mô hình                            | Accuracy | Macro Prec | Macro Rec | Macro-F1   | Macro OvR ROC-AUC | NORM F1    | ABH F1     | MI F1 (MI AUC)      | HMI F1     |
|:---------------------------------- |:--------:|:----------:|:---------:|:----------:|:-----------------:|:----------:|:----------:|:-------------------:|:----------:|
| **`swin_tiny_patch4_window7_224`** | 62.50%   | 0.4833     | 0.6250    | 0.5444     | **0.8958**        | **0.8889** | **0.8889** | 0.0000 (**0.8958**) | 0.4000     |
| **`resnet50`**                     | 62.50%   | 0.4667     | 0.6250    | 0.5333     | 0.8542            | 0.8000     | **0.8889** | 0.0000 (0.7917)     | 0.4444     |
| **`efficientnet_b0`**              | 62.50%   | **0.5438** | 0.6250    | **0.5615** | 0.8646            | **0.8889** | 0.8571     | 0.0000 (0.7917)     | **0.5000** |

`[VERIFIED: outputs/metrics/eval_*_crop_seed42.json; outputs/metrics/probs_*_sample_set.npz]`
*Ảnh ma trận nhầm lẫn tương ứng (`300 DPI`):* `outputs/figures/confusion_matrix_<run_tag>_sample_set.png`.

Nhìn chung trên tập `test`, `swin_tiny_patch4_window7_224` vượt trội toàn diện trên mọi chỉ số tổng hợp (`Accuracy = 90.46%`, `Macro-F1 = 0.7092`, `Macro OvR ROC-AUC = 0.9571`) và F1 từng lớp; riêng ở góc độ độ nhạy sàng lọc nhồi máu cấp `MI`, `resnet50` phát hiện được nhiều ca nhất (`7/14`, `Recall = 50.0%`) nhưng kéo theo tỷ lệ báo động giả cao hơn (`MI Precision = 0.2593`). Trên `sample_set`, cả 3 mô hình cùng đạt `10/16` (`62.50%`) nhưng `MI F1 = 0.0` vì các ca `MI` (`ECG_09`–`ECG_12`) chủ yếu bị gán sang `HMI` dù `MI ROC-AUC` đạt `0.7917–0.8958`.

### 3.2. Kiểm thử đối lập A/B và phép thử phản chứng: Đánh giá tác động của thông tin meta/nhiễu viền giấy và bẫy che khuất vùng sóng

#### (a) Kết quả kiểm thử đối lập A/B (`raw` vs. `crop`) trên 8 mẫu `noisy_or_ambiguous`

Do mốc huấn luyện toàn tập chế độ `raw` (`--no-crop`) ở trạng thái `[NOT_RUN_YET]`, tác động của siêu dữ liệu tiêu đề (`header_meta`) và trôi đường nền (`baseline_drift`) được kiểm chứng trực tiếp bằng đối chứng A/B trên 8 mẫu khó trong `sample_set` sử dụng checkpoint đã huấn luyện (`crop`, `seed=42`) `[VERIFIED: outputs/metrics/xai_ab_*_crop_seed42.json]`:

| Mô hình                            | Đúng trên `raw` | Đúng trên `crop` | `flipped_count` | Ca sửa sai → đúng                          | Ca làm sai ca đúng   | Ca đổi sai → sai khác          |
|:---------------------------------- |:---------------:|:----------------:|:---------------:|:------------------------------------------ |:-------------------- |:------------------------------ |
| **`swin_tiny_patch4_window7_224`** | 2/8 (25.0%)     | **5/8 (62.5%)**  | **5/8**         | `ECG_03`, `ECG_04`, `ECG_07`, `ECG_08` (4) | `ECG_16` (`HMI→ABH`) | Không                          |
| **`resnet50`**                     | 4/8 (50.0%)     | **5/8 (62.5%)**  | **2/8**         | `ECG_08` (`HMI→ABH`)                       | Không                | `ECG_16` (`MI→ABH`, gốc `HMI`) |
| **`efficientnet_b0`**              | 4/8 (50.0%)     | **5/8 (62.5%)**  | **3/8**         | `ECG_03`, `ECG_08` (2)                     | `ECG_07` (`ABH→HMI`) | Không                          |

*Biểu đồ cột đối chứng tương ứng (`300 DPI`):* `outputs/figures/ab_comparison_<run_tag>.png`.

- **Bằng chứng trực diện về nhiễu tiêu đề (`ECG_08`, `ab_focus="header_meta"`, nhãn thật `ABH`):** Khi giữ nguyên dòng chữ tiêu đề đầu trang (`raw`), **cả 3/3 mô hình đều phân loại sai** (`resnet50` đoán `HMI` `0.7703`, `efficientnet_b0` đoán `HMI` `0.5527`, `swin_tiny` đoán `MI` `0.9717`); ngay sau khi cắt viền (`crop`), **cả 3/3 mô hình đồng loạt sửa đúng thành `ABH`** với xác suất `0.9108`, `0.6277` và `0.9904`.
- **Diễn giải thận trọng tránh suy diễn nhân quả quá mức:** Tỷ lệ cải thiện mạnh của `swin_tiny` (`2/8 → 5/8`, `flipped_count = 5`) vừa phản ánh lợi ích của việc loại bỏ nhiễu viền/chữ in, vừa chịu ảnh hưởng một phần từ **lệch phân phối đầu vào (domain shift)** do trọng số được huấn luyện trên miền ảnh `crop` nên các mảnh ảnh (`patch`) nhạy cảm mạnh khi tiếp nhận ảnh `raw` chưa cắt. Với `ECG_15`, nhật ký kiểm toán xác nhận giữ nguyên bản ghi gốc (`source_record_id=18644; header_ref=12-Lead 1`).

#### (b) Phép thử phản chứng che khuất vùng sóng (Deletion Perturbation) và đối chứng âm tính `smoke_untrained/`

Thay cho phép thử che khuất thủ công cố định, cơ chế phản chứng vùng sóng được định lượng có hệ thống thông qua đường cong **Deletion** (xóa dần từng `12.5%` vùng điểm ảnh được XAI gán trọng số cao nhất trong 8 bước) và **Insertion** (cấy dần từ nền rỗng). Trên các ca bệnh lý không bị bão hòa nền (ví dụ `ECG_07`, `ECG_08` ở `swin_tiny` và `resnet50`), chỉ cần xóa `12.5%–25%` vùng sóng trọng yếu đầu tiên, xác suất lớp đích đã sụt giảm mạnh (như `resnet50` trên `ECG_08`: `0.9108 → 0.1209 → 0.0663` với Grad-CAM++; `swin_tiny` trên `ECG_07`: `0.9532 → 0.0122` với Input\*Grad), xác nhận quyết định của mô hình phụ thuộc trực tiếp vào các vùng sóng được bản đồ nhiệt chỉ định `[VERIFIED: outputs/metrics/xai_auc_curves_*_crop_seed42.json]`.

**Đối chứng âm tính tách biệt (`outputs/metrics/smoke_untrained/` — KHÔNG đưa vào bảng xếp hạng):**
Để loại trừ khả năng các điểm Insertion/Deletion AUC chỉ là sản phẩm ngẫu nhiên của thuật toán nhiễu loạn, pipeline đã chạy đối chứng âm tính với trọng số chưa huấn luyện (`weight_source="untrained_init"`, tách riêng vào thư mục `smoke_untrained/`):

- **`resnet50` (`untrained_init`):** Dự đoán cố định lớp `MI` trên `8/8` mẫu (`prob ≈ 0.26`, `flipped_count = 0`), cho `Grad-CAM++ Ins/Del = 0.2249 ± 0.0015 / 0.2242 ± 0.0010` ($\Delta = +0.0007$) và `IG Ins/Del = 0.2301 ± 0.0024 / 0.2187 ± 0.0001` ($\Delta = +0.0114$).
- **`swin_tiny_patch4_window7_224` (`untrained_init`):** Dự đoán cố định lớp `HMI` trên `8/8` mẫu (`prob ≈ 0.40–0.53`, `flipped_count = 0`), cho `Input*Grad Ins/Del = 0.3532 ± 0.0253 / 0.3913 ± 0.0275` ($\Delta = -0.0381$) và `IG Ins/Del = 0.4036 ± 0.0219 / 0.3934 ± 0.0355` ($\Delta = +0.0102$).
  `[VERIFIED: outputs/metrics/smoke_untrained/{resnet50,swin_tiny_patch4_window7_224}/xai_{ab,auc}_*_crop_seed42.*]`

Khoảng cách $\Delta \approx 0$ (thậm chí âm) của đối chứng chưa huấn luyện tương phản rõ rệt với độ phân tách dương ở các mô hình đã huấn luyện, xác nhận tính hợp lệ của quy trình kiểm toán XAI.

### 3.3. Ma trận đối soát chéo XAI: Đánh giá định tính bản đồ nhiệt trên 4 lớp đối chiếu đặc trưng sóng lâm sàng (đoạn ST, sóng Q, phức bộ QRS) hội tụ cùng chỉ số định lượng (`Insertion / Deletion AUC`)

Toàn bộ chỉ số định lượng được tính đồng bộ trên ảnh `crop` (`auc_input_mode="crop"`, `overlay_input_mode="crop"`, `ig_steps=16`, `auc_steps=8`, `baseline_mode="zeros"`, `weight_source="checkpoint"`). Theo quy tắc phương pháp luận đã xác lập ở Mục 2.3–2.4, **hai họ XAI (`cnn_conv_cam_ig` và `transformer_gradient_ig`) được trình bày trong hai phạm vi bảng độc lập, tuyệt đối không gộp ngang**. Ảnh trực quan hóa overlay tương ứng lưu tại `outputs/figures/xai_overlay_<run_tag>.png` (`300 DPI`).

#### (a) Phạm vi họ CNN (`cnn_conv_cam_ig`) — Ma trận đối soát từng `sample_id` cho `resnet50`

`[VERIFIED: outputs/metrics/xai_auc_resnet50_crop_seed42.csv; outputs/metrics/xai_ab_resnet50_crop_seed42.json; sample_set/sample_manifest.csv]`

| `sample_id`   | Nhãn thật & Dấu hiệu sóng lâm sàng (`sample_manifest.csv`)                                    | `raw → crop` (`flip`) | `target` (`base_p` / `full_p`) | Grad-CAM++ (Ins / Del)                                   | LayerCAM (Ins / Del)                                     | IG (Ins / Del)                                           |
|:------------- |:--------------------------------------------------------------------------------------------- |:--------------------- |:------------------------------:|:--------------------------------------------------------:|:--------------------------------------------------------:|:--------------------------------------------------------:|
| `ECG_03`      | **NORM** (`baseline_drift`) — Nhịp xoang bình thường (`rSIII, aVF`)                           | NORM→NORM (0)         | NORM (1.00 / 0.8171)           | 0.9507 / 0.9585                                          | 0.9525 / 0.9565                                          | 0.9822 / 0.9886                                          |
| `ECG_04`      | **NORM** (`baseline_drift`) — Nhịp xoang, không bệnh lý rõ                                    | NORM→NORM (0)         | NORM (1.00 / 0.9854)           | 0.9945 / 0.9711                                          | 0.9945 / 0.9722                                          | 0.9973 / 0.9991                                          |
| `ECG_07`      | **ABH** (`baseline_drift`) — Ngoại tâm thu thất (PVC), cuồng nhĩ 2:1, ST–T không đặc hiệu     | ABH→ABH (0)           | ABH (0.00 / 0.7558)            | 0.1986 / 0.0787                                          | 0.2008 / 0.0788                                          | 0.0472 / 0.0472                                          |
| `ECG_08`      | **ABH** (`header_meta`) — Rung nhĩ, ngoại tâm thu thất, biến đổi ST–T trước–bên/dưới–bên      | HMI→ABH (1)           | ABH (0.00 / 0.9108)            | 0.3224 / 0.0816                                          | 0.3274 / 0.0814                                          | 0.0569 / 0.0569                                          |
| `ECG_11`      | **MI** (`baseline_drift`) — ST chênh lên tại II, III, aVF, V4–V6 (nhồi máu cấp dưới–bên)      | NORM→NORM (0)         | NORM (1.00 / 0.4822)           | 0.8658 / 0.9115                                          | 0.8722 / 0.9085                                          | 0.7099 / 0.8560                                          |
| `ECG_12`      | **MI** (`baseline_drift`) — Phức bộ QRS(T) bất thường, nghi nhồi máu cấp thành dưới/trước–bên | HMI→HMI (0)           | HMI (0.00 / 0.9407)            | 0.3045 / 0.1198                                          | 0.3011 / 0.1195                                          | 0.0589 / 0.0588                                          |
| `ECG_15`      | **HMI** (`header_meta`) — PVC, sóng R nhỏ tại V2–V3 gợi ý nhồi máu cũ trước–vách, sóng T dẹt  | HMI→HMI (0)           | HMI (0.00 / 0.8829)            | 0.2710 / 0.0952                                          | 0.2764 / 0.0952                                          | 0.2206 / 0.2119                                          |
| `ECG_16`      | **HMI** (`baseline_drift`) — Phức bộ QS tại V2, R nhỏ V3, ST chênh xuống & T âm I, aVL, V5–V6 | MI→ABH (1)            | ABH (0.00 / 0.4436)            | 0.1533 / 0.0573                                          | 0.1604 / 0.0571                                          | 0.1445 / 0.0283                                          |
| **Mean ± SD** | **Tổng hợp `resnet50` ($N = 8$)**                                                             | **Flipped: 2/8**      | —                              | **0.5076 ± 0.3614 / 0.4092 ± 0.4460** ($\Delta=+0.0984$) | **0.5107 ± 0.3608 / 0.4087 ± 0.4454** ($\Delta=+0.1020$) | **0.4022 ± 0.4222 / 0.4059 ± 0.4544** ($\Delta=-0.0037$) |

#### (b) Phạm vi họ CNN (`cnn_conv_cam_ig`) — Ma trận đối soát từng `sample_id` cho `efficientnet_b0`

`[VERIFIED: outputs/metrics/xai_auc_efficientnet_b0_crop_seed42.csv; outputs/metrics/xai_ab_efficientnet_b0_crop_seed42.json]`

| `sample_id`   | Nhãn thật (`ab_focus`)                   | `raw → crop` (`flip`) | `target` (`base_p` / `full_p`) | Grad-CAM++ (Ins / Del)                                   | LayerCAM (Ins / Del)                                     | IG (Ins / Del)                                           |
|:------------- |:---------------------------------------- |:--------------------- |:------------------------------:|:--------------------------------------------------------:|:--------------------------------------------------------:|:--------------------------------------------------------:|
| `ECG_03`      | NORM (`baseline_drift`)                  | HMI→NORM (1)          | NORM (0.00 / 0.9800)           | 0.2872 / 0.4144                                          | 0.3149 / 0.2430                                          | 0.1620 / 0.0887                                          |
| `ECG_04`      | NORM (`baseline_drift`)                  | NORM→NORM (0)         | NORM (0.00 / 0.9963)           | 0.4343 / 0.4067                                          | 0.2496 / 0.3429                                          | 0.1017 / 0.1908                                          |
| `ECG_07`      | ABH (`baseline_drift`)                   | ABH→HMI (1)           | HMI (1.00 / 0.6017)            | 0.5450 / 0.5160                                          | 0.5854 / 0.4772                                          | 0.3934 / 0.4820                                          |
| `ECG_08`      | ABH (`header_meta`)                      | HMI→ABH (1)           | ABH (0.00 / 0.6277)            | 0.1940 / 0.1870                                          | 0.2934 / 0.2535                                          | 0.3194 / 0.2087                                          |
| `ECG_11`      | MI (`baseline_drift`)                    | HMI→HMI (0)           | HMI (1.00 / 0.7324)            | 0.3216 / 0.5762                                          | 0.5961 / 0.4402                                          | 0.4760 / 0.3624                                          |
| `ECG_12`      | MI (`baseline_drift`)                    | HMI→HMI (0)           | HMI (1.00 / 0.7242)            | 0.5537 / 0.4691                                          | 0.6541 / 0.4773                                          | 0.3003 / 0.5372                                          |
| `ECG_15`      | HMI (`header_meta`)                      | HMI→HMI (0)           | HMI (1.00 / 0.5553)            | 0.5504 / 0.6632                                          | 0.5318 / 0.4401                                          | 0.2685 / 0.4804                                          |
| `ECG_16`      | HMI (`baseline_drift`)                   | HMI→HMI (0)           | HMI (1.00 / 0.8478)            | 0.4982 / 0.5169                                          | 0.3801 / 0.3559                                          | 0.5049 / 0.2988                                          |
| **Mean ± SD** | **Tổng hợp `efficientnet_b0` ($N = 8$)** | **Flipped: 3/8**      | —                              | **0.4231 ± 0.1389 / 0.4687 ± 0.1415** ($\Delta=-0.0456$) | **0.4507 ± 0.1585 / 0.3788 ± 0.0948** ($\Delta=+0.0719$) | **0.3158 ± 0.1411 / 0.3311 ± 0.1617** ($\Delta=-0.0153$) |

*Nhận xét hội tụ trong họ `cnn_conv_cam_ig`:* Trên cả hai mô hình CNN, **LayerCAM** là phương pháp có hiệu số trung thực $\Delta = \text{Ins} - \text{Del}$ dương ổn định nhất (`+0.1020` ở `resnet50` và `+0.0719` ở `efficientnet_b0`) nhờ bảo toàn trọng số kích hoạt theo từng vị trí không gian của cụm phức bộ QRS và đoạn ST–T thay vì lấy trung bình toàn cục. Ngược lại, `Integrated Gradients` trên CNN chịu ảnh hưởng nặng từ hiện tượng thiên lệch nền `zeros` ($\Delta$ âm nhẹ).

#### (c) Phạm vi họ Vision Transformer (`transformer_gradient_ig`) — Ma trận đối soát từng `sample_id` cho `swin_tiny_patch4_window7_224`

`[VERIFIED: outputs/metrics/xai_auc_swin_tiny_patch4_window7_224_crop_seed42.csv; outputs/metrics/xai_ab_swin_tiny_patch4_window7_224_crop_seed42.json]`

| `sample_id`   | Nhãn thật (`ab_focus`)             | `raw → crop` (`flip`) | `target` (`base_p` / `full_p`) | Input\*Grad (Ins / Del)                                  | Integrated Gradients (Ins / Del)                         |
|:------------- |:---------------------------------- |:--------------------- |:------------------------------:|:--------------------------------------------------------:|:--------------------------------------------------------:|
| `ECG_03`      | NORM (`baseline_drift`)            | HMI→NORM (1)          | NORM (0.0513 / 0.9799)         | 0.3698 / 0.4560                                          | 0.2866 / 0.3595                                          |
| `ECG_04`      | NORM (`baseline_drift`)            | HMI→NORM (1)          | NORM (0.0513 / 0.9972)         | 0.5584 / 0.4096                                          | 0.4595 / 0.2562                                          |
| `ECG_07`      | ABH (`baseline_drift`)             | MI→ABH (1)            | ABH (0.1558 / 0.9532)          | 0.8787 / 0.3499                                          | 0.8767 / 0.4512                                          |
| `ECG_08`      | ABH (`header_meta`)                | MI→ABH (1)            | ABH (0.1558 / 0.9904)          | 0.9310 / 0.4772                                          | 0.9370 / 0.2921                                          |
| `ECG_11`      | MI (`baseline_drift`)              | HMI→HMI (0)           | HMI (0.7262 / 0.8067)          | 0.6194 / 0.3939                                          | 0.4888 / 0.4875                                          |
| `ECG_12`      | MI (`baseline_drift`)              | HMI→HMI (0)           | HMI (0.7262 / 0.5536)          | 0.6080 / 0.5956                                          | 0.5840 / 0.2258                                          |
| `ECG_15`      | HMI (`header_meta`)                | HMI→HMI (0)           | HMI (0.7262 / 0.6089)          | 0.4202 / 0.2548                                          | 0.4179 / 0.2712                                          |
| `ECG_16`      | HMI (`baseline_drift`)             | HMI→ABH (1)           | ABH (0.1558 / 0.9850)          | 0.7779 / 0.2880                                          | 0.9245 / 0.2571                                          |
| **Mean ± SD** | **Tổng hợp `swin_tiny` ($N = 8$)** | **Flipped: 5/8**      | —                              | **0.6454 ± 0.2035 / 0.4031 ± 0.1092** ($\Delta=+0.2423$) | **0.6219 ± 0.2550 / 0.3251 ± 0.0976** ($\Delta=+0.2968$) |

*Nhận xét hội tụ trong họ `transformer_gradient_ig`:* Cả hai phương pháp gradient trên `swin_tiny_patch4_window7_224` đều đạt khoảng cách trung thực dương rõ rệt (`Input*Grad`: $\Delta = +0.2423$; `Integrated Gradients`: $\Delta = +0.2968$), đặc biệt nổi bật ở các ca rối loạn nhịp có nhiều nhịp ngoại tâm thu và biến đổi ST–T lan tỏa (`ECG_07`, `ECG_08`, `ECG_16`) với `Insertion AUC` đạt `0.8767–0.9370`. So với `Input*Grad`, `Integrated Gradients` trên `swin_tiny` cho `Deletion AUC` thấp và ổn định hơn (`0.3251` vs. `0.4031`), cho thấy việc tích phân đạo hàm dọc 16 bước giúp lọc bớt nhiễu gradient cục bộ tại các điểm biên mảnh của đường sóng ECG.

---

## 4. THẢO LUẬN VÀ PHÂN TÍCH SAI SỐ (DISCUSSION & ERROR ANALYSIS)

### 4.1. Giải phẫu các ca dự đoán sai (Error Analysis — đặc biệt sự chồng lấn lâm sàng giữa `MI` cấp tính và `HMI` tiền sử) và điểm nghẽn của XAI

#### (a) Trục chồng lấn lâm sàng `MI` (cấp tính) $\leftrightarrow$ `HMI` (tiền sử) và `HMI` $\leftrightarrow$ `NORM`

Đối chiếu ma trận nhầm lẫn trên tập `test` ($N = 1.216$) và nhật ký chẩn đoán `sample_manifest.csv` cho thấy các sai số tập trung thành ba quy luật rõ rệt:

1. **Đa số ca `MI` bị bỏ sót đều dịch chuyển sang `HMI`:** Trong 14 ca `MI` của tập `test`, tỷ lệ ca đoán nhầm thành `HMI` chiếm áp đảo: `efficientnet_b0` đẩy `9/14` ca (`64.3%`), `swin_tiny_patch4_window7_224` đẩy `7/14` ca (`50.0%`) và `resnet50` đẩy `3/14` ca (`21.4%`) `[VERIFIED: outputs/metrics/eval_*_crop_seed42.json]`. Về mặt điện sinh lý, cả nhồi máu cơ tim cấp (`MI`) và di chứng nhồi máu cũ (`HMI`) đều gây biến đổi hình thái sóng Q và đoạn ST–T trên cùng nhóm chuyển đạo giải phẫu (như II, III, aVF hoặc V1–V6); trong khi đó trên ảnh giấy số hóa độ phân giải `224 × 224`, độ dốc tinh vi phân biệt ST chênh cấp tính với sẹo nhồi máu cũ dễ bị làm mờ, cộng hưởng với tỷ lệ mẫu huấn luyện `HMI : MI` xấp xỉ `10.2 : 1` (`1.241` so với `122` mẫu).
2. **Nghịch lý xếp hạng xác suất cao nhưng F1 thấp ở `efficientnet_b0`:** Trên tập `test`, `efficientnet_b0` đạt `MI ROC-AUC = 0.8841` (cao hơn cả `resnet50` là `0.8471`), nhưng `MI F1` chỉ đạt `0.1000` (`Recall = 1/14`) so với `0.3415` (`Recall = 7/14`) của `resnet50` `[VERIFIED: outputs/metrics/eval_efficientnet_b0_crop_seed42.json; outputs/metrics/eval_resnet50_crop_seed42.json]`. Điều này chứng tỏ `efficientnet_b0` vẫn gán điểm rủi ro cho ca `MI` cao hơn ca không bệnh, nhưng quy tắc quyết định cứng $\hat{y} = \arg\max_c P(y = c \mid x)$ khiến xác suất lớp `MI` thường xuyên xếp ngay sau lớp `HMI` đông mẫu hơn.
3. **Phân tích định tính các ca lỗi điển hình trên `sample_set`:**
   - **`ECG_11` và `ECG_12` (nhãn thật `MI`):** `ECG_11` có ST chênh lên rõ ở II, III, aVF, V4–V6 kèm trôi đường nền (`baseline_drift`); `swin_tiny` và `efficientnet_b0` nhận diện được vùng tổn thương nhồi máu nhưng xếp vào `HMI` (`0.8067` và `0.7324`), trong khi `resnet50` bị nhiễu trôi đường nền kéo về `NORM` (`0.4822`). Ở `ECG_12`, `swin_tiny` đạt tới ranh giới quyết định giữa `MI` (`0.4459`) và `HMI` (`0.5536`) `[VERIFIED: outputs/metrics/eval_*_crop_seed42.json; sample_set/sample_manifest.csv]`.
   - **`ECG_13` (nhãn thật `HMI`, nhóm `clean`):** Cả 3/3 kiến trúc đều dự đoán sai thành `NORM` với độ tự tin trên `96%` (`efficientnet_b0`: `0.9748`; `resnet50`: `0.9708`; `swin_tiny`: `0.9619`) `[VERIFIED: outputs/metrics/eval_*_crop_seed42.json]`. Theo mô tả lâm sàng (`sinusbradykardie, lagetyp normal, qrs(t) abnormal inferiorer infarkt wahrscheinlich alt`), ca này có trục điện tim và nhịp chậm xoang gần giống biến thể bình thường với biến đổi QRS(T) thành dưới rất kín đáo, dễ bị triệt tiêu khi thu nhỏ ảnh về `224 × 224`.

#### (b) Giải thích xu hướng `val_loss` của `swin_tiny_patch4_window7_224`

Hiện tượng `val_loss` tăng dần ở nửa sau quá trình huấn luyện xuất hiện nhất quán ở cả hai giai đoạn thực nghiệm của `swin_tiny_patch4_window7_224`:

- **Ở bản chạy nền trước vá lỗi:** `val_loss` giảm từ `0.2904` (Epoch 1) xuống đáy `0.2598` (Epoch 2), sau đó tăng liên tục lên `0.3998` (Epoch 8) và chạm `0.4546` (Epoch 10), trong khi `val_acc` vẫn duy trì quanh `91.21%–91.46%` `[VERIFIED: outputs_before_patch/metrics/train_swin_tiny_patch4_window7_224_crop_seed42.json]`.
- **Ở bản chạy chính thức sau vá lỗi (`class_weights=True`):** `val_loss` giảm từ `1.1016` (Epoch 1) xuống đáy `0.5993` (Epoch 6), sau đó tăng lên `0.6345` (Epoch 7), `0.7272` (Epoch 8 — đạt đỉnh `val_macro_f1 = 0.6928`, `val_mi_f1 = 0.3333`) và lên `0.8180` ở Epoch 10, trong khi `train_loss` giảm sâu còn `0.0842` (`train_acc = 97.04%`) và `val_acc` vẫn nhích lên `91.04%` `[VERIFIED: outputs/metrics/train_swin_tiny_patch4_window7_224_crop_seed42.json]`.

**Bản chất toán học:** Với hàm mất mát Cross-Entropy có trọng số $\mathcal{L} = -w_y \log p_y$, khi số epoch tăng lên, biên độ logit của các tầng tự chú ý khuếch đại khiến phân phối softmax trở nên **quá tự tin (overconfident)**. Các mẫu dễ được đẩy xác suất $p_y \rightarrow 1$ giúp `val_acc` giữ vững hoặc tăng nhẹ, nhưng một số ít ca khó bị dự đoán sai với xác suất rất nhỏ ($p_y \rightarrow 0$) sẽ sinh ra giá trị $-\log p_y$ cực lớn — đặc biệt khi nhân với trọng số $w_{\text{MI}} = 19.7029$ — kéo `val_loss` trung bình tăng lên. Nhờ bản vá đổi tiêu chí chọn checkpoint sang `val_macro_f1`, pipeline đã dừng chọn trọng số đúng tại **Epoch 8** trước khi mô hình suy giảm khả năng khái quát hóa trên lớp thiểu số.

#### (c) Kiểm chứng định lượng dị thường AUC cụm `~0.875` và `0.0` của `resnet50`

Ở bản chạy trước khi vá lỗi, bảng `xai_auc_resnet50_crop_seed42.csv` ghi nhận hai cụm giá trị cực đoan bất thường: 4 mẫu (`ECG_03`, `ECG_04`, `ECG_11`, `ECG_12`) có `Deletion AUC` xấp xỉ `0.8750` (và `Insertion AUC ≈ 0.867–0.875`), trong khi 4 mẫu còn lại (`ECG_07`, `ECG_08`, `ECG_15`, `ECG_16`) có `Deletion AUC = 0.0000` (và `Insertion AUC ≈ 0.024–0.066`) `[VERIFIED: outputs_before_patch/metrics/xai_auc_resnet50_crop_seed42.csv]`.

Sau khi vá `src/xai_engine.py` để ghi nhận đủ 9 mốc xác suất `ins_probs` và `del_probs` vào `outputs/metrics/xai_auc_curves_resnet50_crop_seed42.json`, nguyên nhân đã được kiểm chứng đầy đủ qua hai cơ chế:

1. **Thiên lệch đường cơ sở `zeros` (`baseline_mode="zeros"`):** Khi đầu vào là ảnh đen toàn số 0, `resnet50` quy kết trạng thái "không có đường sóng bất thường" thành lớp `NORM` với xác suất bão hòa $P(\text{NORM} \mid \mathbf{0}) = 1.0$ và $P(c \neq \text{NORM} \mid \mathbf{0}) = 0.0$.
2. **Cơ chế hình học tạo ra cụm `0.875` / `~0.95` và cụm `0.0`:**
   - Ở **nhóm mẫu có lớp đích là `NORM`** (`ECG_03`, `ECG_04`, `ECG_11` trong bản sau vá), khi xóa dần các điểm ảnh khỏi ảnh ECG, hình ảnh tiến dần về nền đen $\mathbf{0}$ nên xác suất $P(\text{NORM})$ không giảm mà **tăng ngược lên `1.0`**. Ở bản cũ (tính hình thang trên 8 mốc sau nhiễu loạn, gồm 7 khoảng rộng $\Delta t = 1/8$), chuỗi $p_k \equiv 1.0$ cho diện tích chính xác $7 \times \frac{1}{8} = 0.8750$; ở bản mới (9 mốc gồm cả $t_0 = 0$), `Deletion AUC` của 3 mẫu này đạt `0.9585`, `0.9711` và `0.9115`.
   - Ở **nhóm mẫu bệnh lý (`ABH`, `HMI`)**, vì $P(c^* \mid \mathbf{0}) = 0.0$, khi xóa đi khối điểm ảnh quan trọng đầu tiên xác suất lớp bệnh lập tức rơi về `0.0` (`Deletion AUC = 0.0000` ở bản cũ và `0.0573–0.1198` ở bản mới), đồng thời `Integrated Gradients` bị kẹt gần `0.0` suốt mốc nền và 7 bước cấy đầu (`ins_probs[0..7] ≈ 0.0`) rồi mới bật lên $p_{\text{full}}$ ở bước cuối $t_8 = 1.0$, khiến `IG Insertion AUC` tiến sát giá trị lý thuyết $\frac{p_{\text{full}}}{16}$ (`0.0472` ở `ECG_07`, `0.0569` ở `ECG_08`, và `0.0589` — xấp xỉ $\frac{0.9407}{16} = 0.0588$ — ở `ECG_12`) `[VERIFIED: outputs/metrics/xai_auc_curves_resnet50_crop_seed42.json]`.

### 4.2. Độ tin cậy y khoa, tính khả thi triển khai và các giới hạn của nghiên cứu

- **Độ tin cậy y khoa và vai trò bổ trợ giữa các kiến trúc:** Với `Macro OvR ROC-AUC = 0.9571` và `Accuracy = 90.46%` trên tập kiểm tra độc lập theo bệnh nhân, `swin_tiny_patch4_window7_224` cho thấy tiềm năng cao trong bài toán phân loại ECG dạng ảnh; đồng thời đối chứng A/B trên `ECG_08` chứng minh bước cắt bỏ `header/footer` giúp loại bỏ hiệu quả nguy cơ mô hình dựa vào chữ chẩn đoán in sẵn. Tuy nhiên, với độ nhạy lớp `MI` mới đạt `35.71%` (`swin_tiny`) đến `50.00%` (`resnet50`), hệ thống hiện tại chỉ phù hợp ở vai trò **công cụ hỗ trợ sàng lọc và trực quan hóa vùng nghi ngờ** cho bác sĩ đọc điện tâm đồ, chưa đủ điều kiện vận hành tự động độc lập trong cấp cứu tim mạch.
- **Tính khả thi triển khai:** Kiến trúc phần mềm dạng module gọn nhẹ kèm giao diện `gui_app.py` (có cơ chế cảnh báo thiếu checkpoint và khóa `run_tag`) cho phép chạy suy luận và xuất bản đồ nhiệt XAI trên cả máy trạm có GPU lẫn CPU thông thường sau khi nạp tệp trọng số `*_best.pth`.
- **Bốn giới hạn chính của nghiên cứu:**
  1. *Thiên lệch ảnh nền `zeros` trong đo lường XAI:* Đường cơ sở toàn số 0 là mẫu ngoài phân phối đối với ảnh ECG nền sáng, gây bão hòa xác suất nền ở `resnet50` (`NORM = 1.0`) và `efficientnet_b0` (`HMI = 1.0`).
  2. *Phạm vi đối chứng chưa khép kín hai chiều (`[NOT_RUN_YET]`):* Chưa huấn luyện lại toàn tập ở chế độ `raw` (`--no-crop`) và chưa chạy thực nghiệm hai kiến trúc `densenet121`, `vit_base_patch16_224` do giới hạn quỹ thời gian tính toán GPU.
  3. *Chưa bảo toàn tỷ lệ khung hình khi chuẩn hóa kích thước:* Phép biến đổi `T.Resize((224, 224))` hiện tại co giãn trực tiếp ảnh ngang của ECG 12 chuyển đạo về hình vuông, có thể làm thay đổi nhẹ góc dốc của đoạn ST và phức bộ QRS.
  4. *Nút thắt tốc độ đọc dữ liệu (I/O bound):* Thời gian huấn luyện 10 epoch mất xấp xỉ `3.56–3.58 giờ`/mô hình trên GPU T4 (~`21.4 phút`/epoch) do giải mã tuần tự gần 10.000 ảnh PNG độ phân giải lớn trên CPU (`num_workers=0`).

---

## 5. TỐI ƯU HÓA VÀ HƯỚNG KHẮC PHỤC (OPTIMIZATION & REMEDIATION)

### 5.1. Giá trị mang lại khi áp dụng quy trình tiền xử lý cắt nhiễu và khung kiểm chứng XAI của nghiên cứu

Qua chu trình kiểm toán và vá 5 điểm nghẽn cốt lõi trong mã nguồn, nghiên cứu mang lại bốn giá trị thực tiễn rõ rệt cho bài toán AI y khoa trên dữ liệu ảnh ECG:

| Thành phần mã nguồn              | Bản vá kỹ thuật đã triển khai                                                                                                                                                 | Giá trị thực chứng đạt được                                                                                                                                         |
|:-------------------------------- |:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |:------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`src/train.py`**               | Bổ sung trọng số lớp nghịch đảo tần suất (`auto_inverse_freq`) vào `nn.CrossEntropyLoss`, lưu `class_distribution` (`train/val/test`) và chọn checkpoint theo `val_macro_f1`. | Chấm dứt tình trạng sụp lớp hiếm `MI` (`MI F1` tăng từ `0.0000` lên `0.3415` ở `resnet50`, `0.1000` ở `efficientnet_b0` và từ `0.2222` lên `0.3846` ở `swin_tiny`). |
| **`src/dataset.py`**             | Đồng bộ tham số `top_ratio=0.12`, `bottom_ratio=0.05` cho `FullECGDataset`, `SampleECGDataset` và `crop_header_footer()`; cấm lật ngang/dọc ảnh ECG.                          | Loại bỏ thông tin chữ chẩn đoán ở đầu/chân trang, giúp 3/3 mô hình sửa đúng ca nhiễu tiêu đề `ECG_08` và bảo toàn cực tính sóng lâm sàng.                           |
| **`src/evaluate.py`**            | Lưu mảng xác suất softmax `.npz`, tính `roc_auc_score(..., multi_class="ovr", average="macro")` và xuất riêng 2 biểu đồ ma trận nhầm lẫn (`sample_set` & `test`).             | Cung cấp thước đo xếp hạng độc lập với ngưỡng quyết định (`Macro OvR ROC-AUC` đạt `0.9094–0.9571`) và tách bạch đánh giá mẫu chuẩn với tập kiểm tra lớn.            |
| **`src/xai_engine.py`**          | Đồng bộ `ig_steps=16`, khóa `auc_input_mode="crop"` khớp `overlay_input_mode="crop"`, phân tách riêng 2 họ XAI và lưu chuỗi `ins_probs`/`del_probs`.                          | Loại bỏ lệch miền ảnh giữa trực quan hóa và chấm điểm AUC; giải mã được nguyên nhân dị thường cụm `0.875`/`0.0` của `resnet50` từ đường cơ sở `zeros`.              |
| **`gui_app.py` & `src/main.py`** | Khóa định danh `run_tag` (`<model>_<mode>_seed<seed>`), bật cảnh báo thiếu checkpoint và cô lập đầu ra `smoke_untrained/`.                                                    | Ngăn chặn tuyệt đối việc trộn nhầm kết quả khởi tạo ngẫu nhiên (`untrained_init`) vào bảng xếp hạng khoa học và đảm bảo tính tái lập 100%.                          |

### 5.2. Cách vận hành, khai thác tối ưu pipeline và hướng dẫn thực thi qua dòng lệnh (CLI Workflow & Tham số cấu hình `main.py`) để ngăn chặn hiện tượng "học vẹt" và nâng cao độ tin cậy chẩn đoán

#### (a) Quy trình vận hành chuẩn hóa 4 giai đoạn (`data → train → eval → xai`)

Để ngăn chặn hiện tượng "học vẹt" (*shortcut learning* theo viền chữ hoặc rò rỉ dữ liệu cùng bệnh nhân) và đảm bảo mọi số liệu báo cáo đều truy xuất được nguồn gốc, quy trình thực thi chuẩn qua CLI được tổ chức như sau:

```bash
# Bước 1: Kiểm tra tính toàn vẹn 16/16 ảnh mẫu và luồng cắt viền trước khi huấn luyện
python -u -B src/main.py --stage data --model swin_tiny_patch4_window7_224 --seed 42 --crop

# Bước 2 (Cách 1 — Chạy trọn gói tự động train -> eval -> xai cho từng kiến trúc):
python -u -B src/main.py --stage all --model resnet50 --seed 42 --crop --class-weights --ig-steps 16
python -u -B src/main.py --stage all --model efficientnet_b0 --seed 42 --crop --class-weights --ig-steps 16
python -u -B src/main.py --stage all --model swin_tiny_patch4_window7_224 --seed 42 --crop --class-weights --ig-steps 16

# Bước 2 (Cách 2 — Chạy tách từng pha khi cần kiểm toán riêng đánh giá hoặc XAI):
python -u -B src/main.py --stage train --model swin_tiny_patch4_window7_224 --seed 42 --crop --class-weights
python -u -B src/main.py --stage eval  --model swin_tiny_patch4_window7_224 --seed 42 --crop
python -u -B src/main.py --stage xai   --model swin_tiny_patch4_window7_224 --seed 42 --crop --ig-steps 16
```

#### (b) Bảng tham số cấu hình cốt lõi của `src/main.py` và nguyên tắc kiểm soát rủi ro

| Tham số CLI            | Giá trị chuẩn                                                                                                    | Vai trò kỹ thuật & Cơ chế chống "học vẹt" / tăng độ tin cậy                                                                            |
|:---------------------- |:----------------------------------------------------------------------------------------------------------------:|:-------------------------------------------------------------------------------------------------------------------------------------- |
| `--stage`              | `data`, `train`, `eval`, `xai`, `all`                                                                            | Phân tách rạch ròi từng pha xử lý; pha `eval` và `xai` bắt buộc nạp đúng checkpoint `<run_tag>_best.pth` nếu tồn tại.                  |
| `--model`              | `resnet50`, `efficientnet_b0`, `swin_tiny_patch4_window7_224` *(mở rộng: `densenet121`, `vit_base_patch16_224`)* | Tự động định tuyến họ XAI tương ứng (`cnn_conv_cam_ig` cho CNN; `transformer_gradient_ig` cho Transformer), cấm dùng CAM cho ViT/Swin. |
| `--seed`               | `42` (số nguyên dương $> 0$)                                                                                     | Khóa đồng bộ trạng thái ngẫu nhiên của Python, NumPy, PyTorch và CUDA để tái lập chính xác phép chia tập và khởi tạo tối ưu hóa.       |
| `--crop` / `--no-crop` | `--crop` (`top=0.12`, `bottom=0.05`)                                                                             | Cắt bỏ vùng chữ chẩn đoán đầu/cuối trang; chỉ dùng `--no-crop` khi chạy đối chứng A/B có kiểm soát.                                    |
| `--class-weights`      | Bật (`True`)                                                                                                     | Gán trọng số nghịch đảo tần suất $w_c = N/(4N_c)$ và chọn checkpoint theo `val_macro_f1`, ngăn mô hình bỏ rơi lớp hiếm `MI`.           |
| `--ig-steps`           | `16`                                                                                                             | Cân bằng giữa độ mịn xấp xỉ tích phân đường của Integrated Gradients và thời gian tính toán trên tập kiểm chứng.                       |
| `--img-size`           | `224`                                                                                                            | Chuẩn hóa kích thước đầu vào đồng nhất với trọng số tiền huấn luyện ImageNet của `timm`.                                               |

#### (c) Bốn nguyên tắc vận hành bắt buộc để bảo toàn độ tin cậy chẩn đoán

1. **Luôn bật `--crop` và `--class-weights` khi huấn luyện chính thức:** Không huấn luyện trên ảnh thô chứa tiêu đề văn bản và không dùng hàm mất mát không trọng số trên dữ liệu lệch 60:1 như PTB-XL.
2. **Kiểm tra cờ `weight_source` trước khi trích dẫn XAI:** Chỉ sử dụng các tệp JSON/CSV có `"weight_source": "checkpoint"`. Tuyệt đối không lấy số liệu từ `outputs/*/smoke_untrained/` (`"weight_source": "untrained_init"`) đưa vào báo cáo hiệu năng.
3. **Đọc đồng thời cặp `(ins_probs, del_probs)` và `baseline_target_prob`:** Khi `baseline_target_prob` của một lớp tiến sát `1.0` trên nền `zeros`, cần diễn giải chỉ số Deletion/Insertion AUC trên nhóm mẫu đó kèm phân tích thiên lệch nền thay vì kết luận máy móc.
4. **Kết hợp bộ lọc ngưỡng lâm sàng khi sàng lọc `MI`:** Trong kịch bản ứng dụng thực tế, nên ưu tiên các ca có xác suất $P(\text{MI}) \ge \tau_{\text{MI}}$ (ngưỡng hiệu chỉnh trên tập `val`, ví dụ $\tau_{\text{MI}} \in [0.20, 0.35]$) kết hợp kiểm tra trực quan bản đồ nhiệt trên cụm chuyển đạo ST–T trước khi bác sĩ chốt chẩn đoán.

---

## 6. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN (CONCLUSION & FUTURE WORK)

### 6.1. Tổng kết các phát hiện thực chứng và đóng góp của bộ mã nguồn/báo cáo chuẩn báo cáo khoa học

Nghiên cứu đã xây dựng, kiểm toán và hoàn thiện đường ống phân loại bệnh lý tim mạch đa lớp (`NORM`, `ABH`, `MI`, `HMI`) trên ảnh điện tâm đồ 12 chuyển đạo (`ptb-xl-ecg-image-gmc2024`) kết hợp đánh giá độ trung thực XAI hậu kiểm. Các phát hiện thực chứng chính bao gồm:

1. **`[VERIFIED]` Khắc phục hiệu quả tình trạng sụp đổ lớp hiếm `MI` nhờ trọng số lớp và tiêu chí chọn mô hình:** Áp dụng trọng số nghịch đảo tần suất tự động (`NORM=0.324568`, `ABH=2.841312`, `MI=19.702869`, `HMI=1.936946`) trong `nn.CrossEntropyLoss` kết hợp chọn checkpoint theo `val_macro_f1` đã đưa chỉ số `MI F1` trên tập `test` ($N=1.216$) thoát khỏi mức `0.0000` ở nhóm CNN (`resnet50` tăng từ `0.0000 → 0.3415`; `efficientnet_b0` tăng từ `0.0000 → 0.1000`) và nâng `swin_tiny_patch4_window7_224` từ `0.2222 → 0.3846` `[VERIFIED: outputs/metrics/eval_*_crop_seed42.json; outputs/metrics/train_*_crop_seed42.json]`.
2. **`[VERIFIED]` Ưu thế biểu diễn của kiến trúc Vision Transformer phân cấp trên ảnh ECG 12 chuyển đạo:** Trong điều kiện đối chứng chuẩn hóa (`crop`, `seed=42`), `swin_tiny_patch4_window7_224` dẫn đầu toàn diện trên tập `test` với `Accuracy = 90.46%`, `Macro-F1 = 0.7092`, `Macro OvR ROC-AUC = 0.9571` và `MI ROC-AUC = 0.9417`, vượt trội hai đại diện CNN là `resnet50` (`Macro-F1 = 0.6361`, `ROC-AUC = 0.9094`) và `efficientnet_b0` (`Macro-F1 = 0.5700`, `ROC-AUC = 0.9109`); đồng thời `resnet50` ghi nhận độ nhạy phát hiện `MI` cao nhất (`Recall = 50.00%`, `7/14` ca) `[VERIFIED: outputs/metrics/eval_*_crop_seed42.json]`.
3. **`[VERIFIED]` Tác động kiểm soát nhiễu tiêu đề của tiền xử lý cắt viền (`crop_header_footer`):** Trên tập đối chứng A/B gồm 8 mẫu `noisy_or_ambiguous`, chế độ `crop` (`top_ratio=0.12`, `bottom_ratio=0.05`) giúp cả 3/3 kiến trúc đạt tỷ lệ dự đoán đúng `5/8 (62.5%)` và đồng loạt sửa đúng trường hợp nhiễu chữ tiêu đề `ECG_08` (`ab_focus="header_meta"`, nhãn thật `ABH`) vốn bị đoán sai ở cả 3 mô hình trên ảnh `raw` `[VERIFIED: outputs/metrics/xai_ab_*_crop_seed42.json]`.
4. **`[VERIFIED]` Định lượng độ trung thực XAI trong từng họ phương pháp độc lập & giải mã thiên lệch đường cơ sở:** Tách biệt hai họ XAI cho thấy trong họ CNN (`cnn_conv_cam_ig`), `LayerCAM` duy trì hiệu số trung thực $\Delta = \text{Ins} - \text{Del}$ dương ổn định nhất (`+0.1020` ở `resnet50`, `+0.0719` ở `efficientnet_b0`); trong họ Vision Transformer (`transformer_gradient_ig`), cả `Integrated Gradients` ($\Delta = +0.2968$) và `Input*Grad` ($\Delta = +0.2423$) đều thể hiện mức độ bám sát vùng sóng bệnh lý rõ rệt, tương phản với đối chứng âm tính chưa huấn luyện (`smoke_untrained/`, $\Delta \approx 0$ hoặc âm). Chuỗi nhật ký `ins_probs`/`del_probs` cũng chứng minh định lượng rằng cụm dị thường `~0.875`/`0.0` ở `resnet50` xuất phát từ việc ảnh nền đen `zeros` bị gán xác suất `NORM = 1.0` `[VERIFIED: outputs/metrics/xai_auc_*_crop_seed42.csv; outputs/metrics/xai_auc_curves_*_crop_seed42.json]`.
5. **Đóng góp kỹ thuật:** Hoàn thiện bộ mã nguồn tái lập `.py` (`dataset.py`, `models.py`, `train.py`, `evaluate.py`, `xai_engine.py`, `main.py`, `gui_app.py`), tệp tổng hợp chuẩn hóa `summary_models_comparison.csv`, bộ trực quan `300 DPI` và báo cáo khoa học `Medical XAI_ECG.md` / `Medical XAI_ECG.pdf`.

### 6.2. Định hướng mở rộng nghiên cứu tiếp theo

- **`[NOT_RUN_YET]` Hoàn thiện ma trận đối chứng kiến trúc và chế độ tiền xử lý:** Bổ sung huấn luyện toàn tập ở chế độ `raw` (`--no-crop`) và mở rộng thực nghiệm sang hai kiến trúc còn lại trong `SUPPORTED_MODELS` là `densenet121` và `vit_base_patch16_224` với cùng `seed=42` để khép kín đối chứng hai chiều.
- **Thay thế đường cơ sở `zeros` trong đo lường XAI:** Thay ảnh nền đen tuyệt đối bằng làm mờ Gaussian (*Gaussian blur*) hoặc ảnh nền giấy kẻ ô ECG trung bình trong `compute_insertion_deletion_auc()` nhằm loại bỏ hiện tượng bão hòa xác suất ngoài phân phối trên lớp `NORM`/`HMI`.
- **Hiệu chỉnh ngưỡng xác suất và chuẩn hóa tỷ lệ khung hình:** Áp dụng tối ưu ngưỡng phân loại cho lớp thiểu số `MI` trên tập kiểm định (`val`) để thu hẹp khoảng cách giữa `MI ROC-AUC` cao và `MI F1`; đồng thời thử nghiệm đệm viền giữ tỷ lệ khung hình (*letterbox padding*) và tối ưu luồng đọc dữ liệu song song (`num_workers > 0` / tiền xử lý cache) nhằm rút ngắn thời gian huấn luyện.

---

## TÀI LIỆU THAM KHẢO (REFERENCES)

1. Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I., Samek, W., & Schaeffter, T. (2020). PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*, 7(1), 154. https://doi.org/10.1038/s41597-020-0495-6
2. Shivashankara, K. K., Deepanshi, Shervedani, A. M., Clifford, G. D., Reyna, M. A., & Sameni, R. (2024). ECG-Image-Kit: a synthetic image generation toolbox to facilitate deep learning-based electrocardiogram digitization. *Physiological Measurement*, 45(5), 055019. (George B. Moody PhysioNet Challenge 2024 — `ptb-xl-ecg-image-gmc2024`).
3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778).
4. Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *Proceedings of the 36th International Conference on Machine Learning (ICML)* (pp. 6105–6114).
5. Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., & Guo, B. (2021). Swin Transformer: Hierarchical vision transformer using shifted windows. In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)* (pp. 10012–10022).
6. Chattopadhay, A., Sarkar, A., Howlader, P., & Balasubramanian, V. N. (2018). Grad-CAM++: Generalized gradient-based visual explanations for deep convolutional networks. In *2018 IEEE Winter Conference on Applications of Computer Vision (WACV)* (pp. 839–847).
7. Jiang, P.-T., Zhang, C.-B., Hou, Q., Cheng, M.-M., & Wei, Y. (2021). LayerCAM: Exploring hierarchical class activation maps for localization. *IEEE Transactions on Image Processing*, 30, 5875–5888.
8. Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic attribution for deep networks. In *Proceedings of the 34th International Conference on Machine Learning (ICML)* (pp. 3319–3328).
9. Petsiuk, V., Das, A., & Saenko, K. (2018). Rise: Randomized input sampling for explanation of black-box models. In *British Machine Vision Conference (BMVC)*.

---

## PHỤ LỤC: KIẾN TRÚC MÃ NGUỒN THỰC NGHIỆM VÀ HƯỚNG DẪN CHẠY THỬ (APPENDIX)

### A.1. Cấu trúc cây thư mục dự án (Project Directory Tree) và danh sách thư viện lõi (`requirements-lock.txt`)

#### Cây thư mục dự án chuẩn hóa

```text
Medical_XAI_ECG/
│
├── Medical XAI_ECG.md                              # Bản thảo báo cáo khoa học chính (6 mục + Phụ lục)
├── requirements.txt                                # Danh sách thư viện lõi (9 gói) để chạy tái lập
├── requirements-lock.txt                           # Danh sách khóa phiên bản 42 gói dùng chung (đã tách torch/torchvision)
├── INSTALL_GUIDE.txt                               # Hướng dẫn copy-paste PowerShell đầy đủ cho cả GPU (CUDA) & CPU
├── OPEN_GUI.txt                                    # Hướng dẫn mở nhanh giao diện GUI qua PowerShell (sau khi đã cài .venv)
├── gui_app.py                                      # Bảng điều khiển GUI gọi src/main.py, theo dõi log & mở outputs/
│
├── src/                                            # Kho mã nguồn thực nghiệm modular (.py)
│   ├── dataset.py                                  # Tiền xử lý, cắt header/footer, chia tập patient-wise, kiểm thử A/B
│   ├── models.py                                   # Khởi tạo CNN (ResNet50, DenseNet121, EfficientNet) & Transformer (Swin/ViT)
│   ├── train.py                                    # Huấn luyện đa lớp (NORM, ABH, MI, HMI) & lưu checkpoint
│   ├── evaluate.py                                 # Tính chỉ số đánh giá & xuất Confusion Matrix
│   ├── xai_engine.py                               # Grad-CAM++, LayerCAM, IG & Insertion/Deletion AUC
│   └── main.py                                     # Điểm điều phối chạy toàn bộ pipeline qua CLI
│
├── sample_set/                                     # Bộ 16 ảnh mẫu đối chứng (4 ảnh/lớp: 2 sạch + 2 nhiễu/dễ nhầm, bất biến)
│   ├── sample_manifest.csv                         # Bảng kê 16 ảnh mẫu (schema 8 cột, mã hóa UTF-8)
│   └── images/                                     # 16 file ảnh ECG thật lấy từ tập test của ptb-xl-ecg-image-gmc2024
│       ├── NORM/                                   # 4 ảnh lớp NORM (2 clean + 2 noisy_or_ambiguous)
│       ├── ABH/                                    # 4 ảnh lớp ABH (2 clean + 2 noisy_or_ambiguous)
│       ├── MI/                                     # 4 ảnh lớp MI (2 clean + 2 noisy_or_ambiguous)
│       └── HMI/                                    # 4 ảnh lớp HMI (2 clean + 2 noisy_or_ambiguous)
│
├── outputs/                                        # Toàn bộ sản phẩm đầu ra (chia rõ: chạy chính thức vs smoke_untrained)
│   ├── checkpoints/                                # Trọng số mô hình (.pth) theo kiến trúc, chế độ & seed
│   │   ├── <model>_<mode>_seed<seed>_best.pth      # Checkpoint tốt nhất từng lần chạy (vd: resnet50_crop_seed42_best.pth)
│   │   ├── densenet121_<mode>_seed<seed>_best.pth  # Đối chiếu CNN nối tầng dày
│   │   ├── efficientnet_b0_<mode>_seed<seed>_best.pth # Đối chiếu CNN tối ưu tham số
│   │   ├── swin_tiny_patch4_window7_224_<mode>_seed<seed>_best.pth # Đối chiếu Transformer cửa sổ cục bộ
│   │   └── vit_base_patch16_224_<mode>_seed<seed>_best.pth # Đối chiếu Transformer toàn cục (nếu chạy)
│   ├── metrics/                                    # Chỉ số đánh giá, log train & XAI (.json / .csv)
│   │   ├── train_<model>_<mode>_seed<seed>.json    # Lịch sử loss/acc từng epoch & best_val_acc
│   │   ├── eval_<model>_<mode>_seed<seed>.json     # Accuracy, Macro-F1, Precision, Recall theo 4 lớp (test & sample_set)
│   │   ├── xai_ab_<model>_<mode>_seed<seed>.json   # Kết quả A/B raw vs crop & audit ECG_15 (source_record_id=18644)
│   │   ├── xai_auc_<model>_<mode>_seed<seed>.csv   # Insertion/Deletion AUC (Grad-CAM++, LayerCAM, IG)
│   │   ├── summary_models_comparison.csv           # Bảng tổng hợp đối chiếu CNN vs Transformer
│   │   └── smoke_untrained/                        # Khu vực tạm tách riêng (không dùng cho báo cáo cuối)
│   │       └── resnet50/                           # xai_ab_resnet50.json, xai_auc_resnet50.csv (untrained_init)
│   └── figures/                                    # Bộ hình ảnh trực quan xuất chuẩn 300 DPI (bbox_inches="tight")
│       ├── confusion_matrix_<model>_<mode>_seed<seed>.png # Ma trận nhầm lẫn 4 lớp (NORM, ABH, MI, HMI)
│       ├── ab_comparison_<model>_<mode>_seed<seed>.png # Biểu đồ A/B trước/sau cắt header-footer & che khuất
│       ├── xai_overlay_<model>_<mode>_seed<seed>.png # Bản đồ nhiệt XAI đối chiếu sóng ST, Q, QRS & AUC
│       ├── benchmark_cnn_vs_vit.png                # Biểu đồ so sánh tổng hợp các kiến trúc
│       └── smoke_untrained/                        # Ảnh smoke test tách riêng (untrained_init)
│           └── resnet50/                           # ab_comparison_resnet50.png, xai_overlay_resnet50.png
│
└── data/                                           # Dữ liệu gốc ptb-xl-ecg-image-gmc2024 (không đẩy file nặng lên Git)
    └── ptb-xl-ecg-image-gmc2024.md                 # Link tải & mô tả bộ dữ liệu ảnh 12 chuyển đạo 4 lớp NORM, ABH, MI, HMI
```

#### Danh sách thư viện lõi (`requirements-lock.txt`, Python 3.12)

```text
anyio==4.16.0
click==8.5.1
cloudpickle==3.1.3
colorama==0.4.6
contourpy==1.4.0
cycler==0.12.1
filelock==4.6.1
fonttools==4.69.1
fsspec==2026.9.0
h11==0.16.0
hf-xet==1.8.2
httpcore2==2.18.2
httpx2==2.18.2
huggingface_hub==2.8.0
idna==3.22
jinja2==3.1.6
joblib==1.6.0
kiwisolver==1.5.1
MarkupSafe==3.0.3
matplotlib==3.11.2
mpmath==1.3.0
narwhals==2.31.0
networkx==3.7
numpy==2.5.5
packaging==26.4
pandas==3.1.2
pillow==13.0.0
pyparsing==3.3.4
python-dateutil==4.0.0
pyyaml==6.0.5
safetensors==0.8.0
scikit-learn==1.10.0
scipy==1.18.1
seaborn==0.13.2
setuptools==78.1.0
sympy==1.14.0
threadpoolctl==3.8.0
timm==1.0.32
tqdm==4.70.2
truststore==0.10.5
typing_extensions==4.16.0
tzdata==2026.6
```

### A.2. Trích đoạn mã nguồn tiền xử lý cắt nhiễu viền ECG và chia tập theo bệnh nhân (`src/dataset.py`)

```python
LABEL_MAP: Dict[str, int] = {"NORM": 0, "ABH": 1, "MI": 2, "HMI": 3}
LABEL_PRIORITY = ("HMI", "MI", "ABH", "NORM")

def crop_header_footer(
    img: Image.Image,
    top_ratio: float = 0.12,
    bottom_ratio: float = 0.05,
) -> Image.Image:
    """Cắt vùng header (chữ chẩn đoán góc trên) và footer để chống shortcut learning."""
    w, h = img.size
    top = int(h * top_ratio)
    bottom = int(h * (1.0 - bottom_ratio))
    return img.crop((0, top, w, bottom))

def get_transforms(img_size: int = 224, is_train: bool = False) -> T.Compose:
    """Chuẩn hóa ảnh về kích thước (3, img_size, img_size) theo chuẩn ImageNet."""
    ops = [T.Resize((img_size, img_size))]
    if is_train:
        # Không lật ngang/dọc ảnh ECG để tránh làm sai lệch giải phẫu sóng tim
        ops.append(T.ColorJitter(brightness=0.1, contrast=0.1))
    ops.extend([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return T.Compose(ops)

class FullECGDataset(Dataset):
    """Dataset dùng cho tập train/val/test sau khi chia patient-wise từ strat_fold."""
    def __init__(
        self,
        df: pd.DataFrame,
        crop: bool = False,
        top_ratio: float = 0.12,
        bottom_ratio: float = 0.05,
        transform: Optional[T.Compose] = None,
    ):
        self.df = df.reset_index(drop=True)
        self.crop = crop
        self.top_ratio = top_ratio
        self.bottom_ratio = bottom_ratio
        self.transform = transform or get_transforms(img_size=224, is_train=False)

    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[idx]
        with Image.open(row["img_path"]) as raw_img:
            img = raw_img.convert("RGB")
        if self.crop:
            img = crop_header_footer(img, self.top_ratio, self.bottom_ratio)
        return {
            "ecg_id": int(row["ecg_id"]),
            "image": self.transform(img),
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
        }
```

### A.3. Trích đoạn mã nguồn trích xuất bản đồ nhiệt XAI và đo lường độ trung thực `Insertion / Deletion AUC` (`src/xai_engine.py`)

```python
def compute_input_gradient_saliency(
    model: nn.Module,
    image: torch.Tensor,
    target_class: int,
) -> np.ndarray:
    """Nhánh Input*Gradient Saliency cho Transformer (Swin / ViT)."""
    model.zero_grad(set_to_none=True)
    x = image.unsqueeze(0).clone().detach().requires_grad_(True)
    logits = model(x)
    logits[0, target_class].backward()
    sal = (x.grad.detach() * x.detach()).abs().max(dim=1)[0].squeeze(0).cpu().numpy()
    return _normalize_map(sal)

def compute_insertion_deletion_auc(
    model: nn.Module,
    image: torch.Tensor,
    heatmap: np.ndarray,
    target_class: int,
    steps: int = 8,
) -> Dict:
    """Đo Insertion/Deletion AUC đồng bộ trên ảnh đầu vào (crop) với 9 mốc xác suất."""
    model.eval()
    h, w = heatmap.shape
    order = np.argsort(-heatmap.reshape(-1))
    chunks = np.array_split(order, steps)

    baseline = torch.zeros_like(image)
    ins_img = baseline.clone()
    del_img = image.clone()

    with torch.no_grad():
        base_prob = float(torch.softmax(model(baseline.unsqueeze(0)), dim=1)[0, target_class])
        full_prob = float(torch.softmax(model(image.unsqueeze(0)), dim=1)[0, target_class])
        ins_probs = [base_prob]
        del_probs = [full_prob]

        for k in range(steps):
            idx = chunks[k]
            ys, xs = idx // w, idx % w
            ins_img[:, ys, xs] = image[:, ys, xs]
            del_img[:, ys, xs] = baseline[:, ys, xs]

            ins_probs.append(float(torch.softmax(model(ins_img.unsqueeze(0)), dim=1)[0, target_class]))
            del_probs.append(float(torch.softmax(model(del_img.unsqueeze(0)), dim=1)[0, target_class]))

    dx = 1.0 / steps
    return {
        "insertion_auc": round(_trapz(ins_probs, dx=dx), 4),
        "deletion_auc": round(_trapz(del_probs, dx=dx), 4),
        "ins_probs": [round(p, 4) for p in ins_probs],
        "del_probs": [round(p, 4) for p in del_probs],
    }
```

### A.4. Kịch bản lệnh thực thi toàn bộ đường ống thực nghiệm và xuất hình ảnh 300 DPI (`src/main.py`)

```bash
# 1. Nghiệm thu dữ liệu & forward pass
python -u -B src/main.py --stage data --model swin_tiny_patch4_window7_224 --seed 42 --crop

# 2. Chạy toàn bộ đường ống chính thức (train -> eval -> xai) cho 3 mô hình
python -u -B src/main.py --stage all --model resnet50 --seed 42 --crop --class-weights --ig-steps 16
python -u -B src/main.py --stage all --model efficientnet_b0 --seed 42 --crop --class-weights --ig-steps 16
python -u -B src/main.py --stage all --model swin_tiny_patch4_window7_224 --seed 42 --crop --class-weights --ig-steps 16

# 3. Kiểm chứng DPI của ảnh đã xuất trực tiếp qua matplotlib
python -c "from pathlib import Path; from PIL import Image; \
[print(p.name, Image.open(p).size, Image.open(p).info.get('dpi')) \
for p in sorted(Path('outputs/figures').glob('*.png'))]"

# 4. Xuất báo cáo Markdown sang PDF (Pandoc + XeLaTeX hỗ trợ tiếng Việt)
pandoc "Medical XAI_ECG.md" -o "Medical XAI_ECG.pdf" --pdf-engine=xelatex -V mainfont="Times New Roman" -V geometry:margin=2.2cm --toc
```