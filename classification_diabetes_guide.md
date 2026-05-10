# Bài Toán Phân Loại (Classification) — Dự Đoán Bệnh Tiểu Đường (BRFSS 2015)

> **Mục tiêu:** Xây dựng và triển khai mô hình phân loại dự đoán mức độ tiểu đường của bệnh nhân dựa trên tập dữ liệu BRFSS 2015 (hơn 250.000 bản ghi, 21 đặc trưng), đạt độ chính xác từ **93% – 96%**, kết hợp giao diện web cho phép người dùng nhập dữ liệu, nhận kết quả dự đoán và phản hồi để cải thiện mô hình liên tục.

---

## Tổng Quan Quy Trình

```
Thu thập dữ liệu → Tiền xử lý → Huấn luyện & Đánh giá → So sánh mô hình → Triển khai Web → Cải tiến liên tục
```

Toàn bộ quy trình gồm **4 bước chính**, được lặp lại theo vòng phản hồi liên tục từ người dùng thực tế.

---

## Bước 1 — Thu Thập Dữ Liệu

**Yêu cầu tối thiểu:**
- Tối thiểu **100.000 bản ghi** (tập BRFSS 2015 cung cấp hơn 250.000).
- Tối thiểu **20 thuộc tính** — ưu tiên dữ liệu dạng text hoặc hỗn hợp.
- Hạn chế tập dữ liệu có quá nhiều giá trị ngoại lai (outliers) ngay từ đầu.

**Nhãn mục tiêu (Label) — 3 lớp phân loại:**

| Nhãn | Ý nghĩa |
|------|---------|
| `0` | Không mắc tiểu đường hoặc chỉ mắc trong thai kỳ |
| `1` | Tiền tiểu đường (Prediabetes) |
| `2` | Tiểu đường (Diabetes) |

> ⚠️ Lưu ý: Tập dữ liệu y tế thường có **mất cân bằng lớp** (class imbalance) — nhóm lớp `0` chiếm đa số. Đây là yếu tố cần xử lý ở bước tiền xử lý. 

---

## Bước 2 — Tiền Xử Lý Dữ Liệu

Tiền xử lý là bước quyết định chất lượng đầu vào của mô hình. Thực hiện tuần tự theo các giai đoạn sau:

### 2.1 Xử Lý Mất Cân Bằng Lớp

Khi tỷ lệ giữa các nhãn chênh lệch lớn, mô hình có xu hướng thiên về lớp chiếm đa số, bỏ qua các lớp thiểu số quan trọng. Cần áp dụng ít nhất một trong các kỹ thuật:

- **Oversampling:** Tăng số lượng mẫu của lớp thiểu số (ví dụ: SMOTE).
- **Undersampling:** Giảm số lượng mẫu của lớp đa số.
- **Class weight:** Điều chỉnh trọng số lớp trong hàm mất mát của mô hình.

### 2.2 Xử Lý Giá Trị Ngoại Lai (Outlier Handling)

> **Pipeline trong repo Datamining:** Không có bước cắt IQR hay loại bỏ ngoại lai tự động trên dữ liệu; huấn luyện dùng ma trận feature ngay sau `split_dataset`.

> **Nguyên tắc quan trọng với dữ liệu y tế:** Giá trị ngoại lai có thể là lỗi nhập liệu, nhưng cũng có thể là tín hiệu bệnh lý quan trọng. Cần phân tích trước khi loại bỏ.

**Các phương pháp phát hiện ngoại lai:**

**a) Thống kê (Statistical):**
- Tính giá trị nằm ngoài khoảng **Mean ± 2σ** hoặc **Mean ± 3σ** (σ = độ lệch chuẩn).
- Dùng **Boxplot** để trực quan hóa các điểm nằm ngoài khoảng `1.5 × IQR`.
- Phù hợp cho các đặc trưng số liên tục như **BMI**, **Age**.

**b) Khoảng cách (Distance-based):**
- Một hồ sơ bị coi là ngoại lai nếu không có đủ "hàng xóm" gần trong không gian đặc trưng.
- Hữu ích khi phân phối thống kê của dữ liệu chưa rõ ràng.

**c) Mật độ cục bộ — LOF (Local Outlier Factor):**
- Đánh giá mức độ cô lập của một điểm so với mật độ vùng lân cận.
- **Đặc biệt hiệu quả** với tập dữ liệu mất cân bằng lớp vì các vùng mật độ khác nhau giữa nhóm bình thường và nhóm bệnh.

**d) Phân cụm (Clustering):**
- Gom dữ liệu vào các cụm; những điểm không thuộc cụm nào hoặc nằm quá xa tâm cụm → xác định là ngoại lai.

**e) Làm mịn (Binning):**
- Dùng khi muốn **giữ lại dữ liệu** nhưng giảm tác động của nhiễu cục bộ.
- Sắp xếp và chia dữ liệu thành các giỏ (bins) bằng nhau, thay thế giá trị bằng **mean**, **median**, hoặc giá trị biên giỏ.

### 2.3 Lựa Chọn Đặc Trưng (Feature Selection)

Trong số 21 đặc trưng, không phải tất cả đều có ảnh hưởng ngang nhau đến nhãn dự đoán:

- Vẽ **Heatmap tương quan (Correlation Heatmap)** giữa từng đặc trưng với nhãn mục tiêu.
- Chọn các đặc trưng có **hệ số tương quan cao** với nhãn.
- Loại bỏ các đặc trưng dư thừa hoặc tương quan chéo lẫn nhau (multicollinearity).

> Ví dụ: Nếu `BMI` và `HighBP` có tương quan mạnh với nhãn tiểu đường, ưu tiên giữ lại chúng.

### 2.4 Chia Tập Dữ Liệu

Chia dữ liệu theo tỷ lệ phổ biến:

```
Toàn bộ dữ liệu
    ├── Tập Train (70–80%): Dùng để huấn luyện mô hình
    ├── Tập Validation (0–10%): Dùng để tinh chỉnh tham số (nếu cần)
    └── Tập Test (20%): Dùng để đánh giá mô hình cuối cùng — hoàn toàn độc lập
```

> ⚠️ Tập Test **không được chạm vào** trong quá trình huấn luyện và tinh chỉnh. Đây là bộ dữ liệu mô phỏng dữ liệu thực tế chưa biết nhãn.

### 2.5 Chuẩn Hóa Dữ Liệu (Normalization)

**Phương pháp sử dụng: Z-Score Normalization**

$$z = \frac{x - \mu}{\sigma}$$

- **Lý do chọn Z-Score:** Hiệu quả khi không biết rõ giá trị min/max thực tế, và khi dữ liệu vẫn còn ngoại lai sót lại (Min-Max dễ bị kéo lệch bởi ngoại lai).

**Quy tắc bắt buộc khi chuẩn hóa:**

1. **Fit (tính Mean và Std)** chỉ trên **tập Train**.
2. **Transform (áp dụng chuẩn hóa)** lên cả 3 tập: Train, Validation, Test.

> Lý do: Nếu fit trên toàn bộ dữ liệu (bao gồm cả Test), mô hình sẽ "biết" trước thông tin của tập Test — đây là **data leakage**, làm kết quả đánh giá sai lệch.

---

## Bước 3 — Huấn Luyện Mô Hình

### 3.1 Ba Thuật Toán Được Chọn

Ba thuật toán dưới đây được ưu tiên vì **dễ giải thích**, phù hợp với người mới học, đồng thời đủ mạnh cho bài toán y tế.

---

#### Mô hình 1: Cây Quyết Định (Decision Tree — C4.5 / CART)

**Cơ chế hoạt động:**
Xây dựng cấu trúc cây phân nhánh theo chiều từ trên xuống (top-down). Tại mỗi nút, thuật toán chọn thuộc tính phân chia tối ưu dựa trên một độ đo:

- **C4.5** dùng **Gain Ratio** — cải tiến từ Information Gain, tránh thiên vị thuộc tính có nhiều giá trị phân biệt.
- **CART** dùng **Gini Index** — đo độ không thuần nhất, luôn tạo cây nhị phân (2 nhánh mỗi nút).

**Ưu điểm:** Trực quan, dễ đọc, hỗ trợ trích xuất luật IF-THEN, cung cấp **feature importance** tự nhiên.

**Kỹ thuật cắt tỉa (Pruning):** Sau khi cây được xây dựng, áp dụng pruning để loại bỏ các nhánh nhiễu — giúp tránh **overfitting**.

**Tham số quan trọng cần tinh chỉnh:**
- `max_depth`: Giới hạn chiều sâu tối đa của cây. Cây càng sâu → nguy cơ overfitting càng cao.
- `min_samples_split`: Số mẫu tối thiểu để một nút tiếp tục phân chia.
- `min_samples_leaf`: Số mẫu tối thiểu tại một nút lá.

**Phù hợp với tập BRFSS 2015:** C4.5 và CART xử lý tốt đặc trưng liên tục (BMI, Age) và dữ liệu nhiễu. **Không nên dùng ID3** vì ID3 không xử lý được đặc trưng liên tục và bị thiên vị.

---

#### Mô hình 2: Phân Loại Bayes Ngây Thơ (Naïve Bayes)

**Cơ chế hoạt động:**
Áp dụng Định lý Bayes để tính xác suất một đối tượng thuộc về lớp nào, dựa trên từng đặc trưng độc lập:

$$P(C|X) \propto P(C) \times \prod_{i=1}^{n} P(x_i|C)$$

Giả định: Các đặc trưng **hoàn toàn độc lập** với nhau (đây là giả định "ngây thơ").

**Ưu điểm:** Tốc độ huấn luyện và dự đoán cực nhanh, hoạt động tốt ngay cả với ít dữ liệu, dễ hiểu về mặt xác suất.

**Tham số quan trọng:**
- `var_smoothing` (GaussianNB): Giá trị làm mịn để tránh xác suất bằng 0 khi có đặc trưng chưa từng gặp trong huấn luyện.

---

#### Mô hình 3: Support Vector Machine (SVM)

**Cơ chế hoạt động:**
Tìm **siêu phẳng (hyperplane)** tối ưu phân tách các lớp với biên (margin) lớn nhất. Với dữ liệu phi tuyến tính, SVM dùng **kernel trick** để biến đổi dữ liệu lên không gian chiều cao hơn, nơi các lớp có thể được phân tách tuyến tính.

**Ưu điểm:** Hiệu quả cao với dữ liệu nhiều chiều, tổng quát hóa tốt, ít bị overfitting với kernel phù hợp.

**Tham số quan trọng cần tinh chỉnh:**
- `C`: Tham số điều chuẩn (regularization). `C` lớn → mô hình cố gắng phân loại đúng mọi điểm → dễ overfitting.
- `kernel`: Loại kernel (`linear`, `rbf`, `poly`). Với dữ liệu y tế phức tạp, `rbf` thường hiệu quả.
- `gamma`: Bán kính ảnh hưởng của từng điểm dữ liệu (chỉ với kernel `rbf`).

---

### 3.2 Tìm Tham Số Tối Ưu

Thực hiện **Grid Search kết hợp K-Fold Cross-Validation** (thường dùng K=5 hoặc K=10):

- Chia tập Train thành K phần bằng nhau.
- Mỗi lần, dùng K-1 phần để train, 1 phần để validate.
- Lặp lại K lần, lấy trung bình kết quả.
- Chọn bộ tham số cho kết quả trung bình tốt nhất trên tập Validation.

> Cross-validation giúp đánh giá mô hình một cách **ổn định hơn**, giảm phụ thuộc vào cách chia dữ liệu ngẫu nhiên.

---

### 3.3 Các Độ Đo Đánh Giá

#### Accuracy (Độ Chính Xác)

$$\text{Accuracy} = \frac{\text{Số dự đoán đúng}}{\text{Tổng số dự đoán}}$$

**Ý nghĩa:** Tỷ lệ phần trăm dự đoán đúng trên tổng số mẫu.

**Giới hạn:** Khi dữ liệu mất cân bằng lớp, Accuracy có thể gây hiểu nhầm. Ví dụ: nếu 90% mẫu thuộc lớp `0`, mô hình luôn đoán `0` sẽ có Accuracy = 90% nhưng hoàn toàn vô dụng.

---

#### F1 Score

$$\text{F1} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

Trong đó:
- **Precision** = Trong số những gì mô hình dự đoán là dương tính, bao nhiêu phần trăm thực sự là dương tính.
- **Recall (Sensitivity)** = Trong số tất cả các mẫu dương tính thực sự, mô hình phát hiện được bao nhiêu phần trăm.

**Ý nghĩa:** F1 là trung bình điều hòa giữa Precision và Recall, cho kết quả cân bằng và đáng tin cậy hơn Accuracy khi dữ liệu mất cân bằng.

**Với bài toán đa lớp (3 nhãn):** Dùng `F1 Macro` (trung bình F1 của từng lớp, không có trọng số) hoặc `F1 Weighted` (trung bình có trọng số theo số lượng mẫu).

---

### 3.4 Chứng Minh Hiện Tượng Overfitting

> **Định nghĩa:** Overfitting (quá khớp) xảy ra khi mô hình "học vẹt" — ghi nhớ dữ liệu huấn luyện thay vì học quy luật tổng quát. Mô hình hoạt động rất tốt trên tập Train nhưng kém trên tập Test.

**Cách phát hiện:**

| Tình huống | Accuracy Train | Accuracy Test | Kết luận |
|-----------|---------------|---------------|----------|
| Bình thường | ~90% | ~89% | Mô hình tốt |
| Overfitting | ~99% | ~72% | Học vẹt — cần điều chỉnh |
| Underfitting | ~65% | ~64% | Mô hình chưa đủ phức tạp |

**Cách xử lý overfitting:**
- Với **Decision Tree**: Giảm `max_depth`, tăng `min_samples_leaf`, áp dụng pruning.
- Với **SVM**: Giảm giá trị `C`.
- Áp dụng **Ensemble Methods** (Bagging, Boosting) để kết hợp nhiều mô hình yếu thành một mô hình mạnh hơn và ít bị overfitting.

---

## Bước 4 — So Sánh Các Mô Hình

### 4.1 Bảng So Sánh

Sau khi tất cả mô hình được huấn luyện và đánh giá trên **tập Test**, lập bảng so sánh:

| Mô hình | Accuracy (Test) | F1 Score (Test) | Thời gian train | Khả năng giải thích |
|---------|----------------|-----------------|-----------------|-------------------|
| Decision Tree (C4.5/CART) | ? | ? | Nhanh | ⭐⭐⭐ Cao |
| Naïve Bayes | ? | ? | Rất nhanh | ⭐⭐ Trung bình |
| SVM | ? | ? | Chậm (với dữ liệu lớn) | ⭐ Thấp |

**Tiêu chí chọn mô hình tốt nhất:** Dựa đồng thời trên Accuracy và F1 Score trên tập Test.

### 4.2 Biểu Đồ Feature Importance (Bắt Buộc)

Vẽ biểu đồ thanh ngang (horizontal bar chart) thể hiện tầm quan trọng của từng đặc trưng trong **cả 3 mô hình**:

- **Decision Tree / CART:** Feature importance được tính trực tiếp từ cây (dựa trên Gini/Gain).
- **Naïve Bayes:** Dùng log-probability hoặc feature weight để ước tính tầm quan trọng.
- **SVM (linear kernel):** Dùng giá trị tuyệt đối của hệ số `coef_`; với `rbf kernel` dùng permutation importance.

> Biểu đồ này giúp xác định: **đặc trưng nào ảnh hưởng nhiều nhất đến dự đoán tiểu đường**, tạo giá trị giải thích cho bác sĩ và người dùng.

**Mục tiêu độ chính xác cuối cùng:** `93% – 96%` trên tập Test.

---

## Ứng Dụng Web — Giao Diện Dự Đoán

### Chức Năng 1: Nhập Dữ Liệu & Dự Đoán

- Xây dựng form nhập liệu với **đúng số đặc trưng đã dùng để train**.
- Sau khi người dùng nhập và bấm "Dự đoán", hệ thống:
  1. Tiền xử lý đầu vào (áp dụng chuẩn hóa Z-Score đã fit trên tập Train).
  2. Đưa vào mô hình tốt nhất.
  3. Hiển thị kết quả: `0` / `1` / `2` kèm xác suất của từng lớp.

### Chức Năng 2: Phản Hồi Người Dùng

Sau khi nhận kết quả dự đoán, người dùng (kết hợp với đánh giá của bác sĩ) có thể xác nhận nhãn thực tế:

```
Dự đoán của mô hình: [1 - Tiền tiểu đường]

Đánh giá thực tế của bạn / bác sĩ là gì?
  ○ 0 — Không mắc tiểu đường
  ○ 1 — Tiền tiểu đường  
  ○ 2 — Tiểu đường

[Xác nhận phản hồi]
```

**Xử lý phản hồi:**
- Nếu nhãn thực tế **khác** nhãn dự đoán → ghi nhận bản ghi này vào **tập dữ liệu lỗi mới**.
- Nếu nhãn thực tế **đồng nhất** → xác nhận mô hình dự đoán đúng.

---

## Cải Tiến Mô Hình — Vòng Lặp Liên Tục

Đây là cơ chế giúp mô hình **tự cải thiện theo thời gian** dựa trên phản hồi thực tế:

```
Người dùng phản hồi dự đoán sai
          ↓
Lưu bản ghi (đặc trưng + nhãn thực) vào Dataset Lỗi
          ↓
   Đã tích lũy đủ ngưỡng?  ──── Chưa đủ ──→ Tiếp tục thu thập
          ↓ Đủ rồi
Gộp Dataset Lỗi vào Tập Train ban đầu
          ↓
  Huấn luyện lại toàn bộ mô hình
          ↓
  Đánh giá lại trên Tập Test gốc
          ↓
       Cập nhật mô hình triển khai
```

**Xác định ngưỡng tái huấn luyện:**
- Gợi ý: Tái huấn luyện khi tích lũy được **500 – 1.000 bản ghi lỗi** mới, hoặc theo định kỳ (ví dụ: hàng tuần/tháng).
- Cần kiểm tra lại tỷ lệ cân bằng lớp trong tập dữ liệu gộp trước khi huấn luyện lại.

---

## Tóm Tắt Luồng Toàn Bộ Hệ Thống

```
[Dữ liệu BRFSS 2015 - 250k+ bản ghi, 21 đặc trưng]
           ↓
[Tiền xử lý: Outlier → Feature Selection → Train/Test Split → Z-Score]
           ↓
[Huấn luyện 3 mô hình: Decision Tree | Naïve Bayes | SVM]
           ↓
[Đánh giá: Accuracy & F1 Score | Feature Importance Chart]
           ↓
[Chọn mô hình tốt nhất → Triển khai lên Web]
           ↓
[Người dùng nhập dữ liệu → Nhận kết quả dự đoán]
           ↓
[Người dùng phản hồi nhãn thực tế]
           ↓
[Lưu dữ liệu sai → Đủ ngưỡng → Tái huấn luyện → Cập nhật mô hình]
```

---

*Tài liệu này tổng hợp đầy đủ lý thuyết Classification, quy trình thực hiện, chi tiết từng thuật toán, cách đánh giá mô hình và cơ chế cải tiến liên tục — phục vụ cho bài toán dự đoán bệnh tiểu đường trên tập dữ liệu BRFSS 2015.*
