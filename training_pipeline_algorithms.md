# Thuật toán trong pipeline: tiền xử lý, huấn luyện và huấn luyện lại

Tài liệu này mô tả **các thuật toán / phương pháp** được dùng trong dự án phân loại `Diabetes_012`, và **vai trò của chúng** trong từng giai đoạn: chuẩn bị dữ liệu, huấn luyện có kiểm định chéo, đánh giá, và huấn luyện lại từ feedback.

**Mã nguồn tham chiếu chính**

- `notebooks/ml_pipeline.py` — pipeline SMOTE → chuẩn hóa → mô hình; `train_models`, `evaluate_model`, `split_dataset`, v.v.
- `src/config.py` — đường dẫn dữ liệu, tỷ lệ chia tập, siêu tham số dự án.
- `notebooks/06_retrain_from_feedback.ipynb` — gộp feedback JSONL với dữ liệu gốc rồi gọi lại cùng `train_models`.

---

## 1. Tiền xử lý và chuẩn bị dữ liệu

### 1.1. Đọc và kiểm tra dữ liệu (`read_and_validate_data`)

**Làm gì:** Đọc CSV bằng pandas, kiểm tra có cột mục tiêu `Diabetes_012`, rồi **loại bỏ** các cột cấu hình sẵn trong `DROPPED_FEATURES` (`Fruits`, `NoDocbcCost`, `Sex`, `AnyHealthcare`) nếu tồn tại.

**Vai trò:** Chuẩn hóa schema đầu vào cho toàn pipeline; giảm chiều dữ liệu theo quyết định dự án (không phải thuật toán học máy tự động, mà là **lựa chọn đặc trưng cố định**).

### 1.2. Chia tập huấn luyện / kiểm định / kiểm tra (`train_test_split` lặp hai lần)

**Thuật toán:** Lấy mẫu ngẫu nhiên có kiểm soát (`random_state`), với **`stratify=y`** để **mỗi tập giữ gần đúng tỷ lệ các lớp** như tập gốc.

**Quy trình trong code:**

1. Lần 1: tách **test** (`TEST_SIZE = 0.2`).
2. Lần 2: từ phần còn lại, tách **validation** với tỷ lệ tương ứng `VALIDATION_SIZE = 0.1` trên toàn bộ dữ liệu (sau bước 1).

**Vai trò:** Có tập **test** độc lập cho đánh giá cuối; có **validation** để xem hiệu năng trong quá trình thử nghiệm; **train** dùng cho `GridSearchCV`. Stratify giúp các lớp hiếm không bị “rơi hết” vào một tập.

### 1.3. `ColumnTransformer` + `StandardScaler` (chuẩn hóa z-score)

**Thuật toán chuẩn hóa:** Với từng đặc trưng số, sau khi **fit chỉ trên dữ liệu huấn luyện** của fold/pipeline:

\[
x' = \frac{x - \mu}{\sigma}
\]

(trong thực tế sklearn dùng ước lượng ổn định hơn cho \(\sigma\), nhưng ý tưởng là chuẩn hóa về thang đo tương đối đồng nhất).

**`ColumnTransformer`:** Áp `StandardScaler` lên danh sách cột số (`feature_names`), phần còn lại `remainder="drop"`.

**Vai trò trong pipeline:**

- Đưa các đặc trưng về cùng **thang đo** (quan trọng cho **Gaussian Naive Bayes** vì giả định phân phối theo từng chiều phụ thuộc vào scale).
- Cây quyết định ít nhạy với monotonic transform tuyến tính hơn so với khoảng cách-based methods, nhưng chuẩn hóa vẫn **nhất quán** giữa các bước và các mô hình trong cùng pipeline.

**Lưu ý rò rỉ dữ liệu:** Scaler chỉ được fit trong nhánh huấn luyện của từng fold (sau SMOTE trong pipeline huấn luyện), không fit trên validation/test — đúng theo `leakage_checklist()` trong `ml_pipeline.py`.

---

## 2. Cân bằng lớp trong huấn luyện (SMOTE)

### 2.1. SMOTE (Synthetic Minority Over-sampling Technique)

**Ý tưởng:** Với mỗi mẫu thuộc lớp thiểu số cần tăng cường, tìm **`k` láng giềng gần nhất** (khoảng cách Euclidean trong không gian đặc trưng; mặc định dự án `k_neighbors=5`). Tạo mẫu tổng hợp bằng **nội suy ngẫu nhiên** trên đoạn thẳng giữa mẫu gốc và một láng giềng (biến thể cổ điển của SMOTE).

**Vai trò:** Tăng số mẫu cho lớp hiếm **trong tập huấn luyện của fold**, giúp mô hình ít bị thiên về lớp đa số. Không thay thế `class_weight` — trong dự án hai cơ chế có thể **bổ sung** nhau (SMOTE ở mức dữ liệu, `class_weight` ở mức hàm mất mát cây).

### 2.2. Chiến lược lấy mẫu tùy chỉnh (`build_smote_strategy`)

**Làm gì:** Không oversample tối đa mọi lớp thiểu số; mà đặt **mục tiêu số mẫu** theo tỷ lệ so với lớp đa số:

- Lớp **1**: nâng lên khoảng **20%** quy mô lớp đa số.
- Lớp **2**: nâng lên khoảng **60%** quy mô lớp đa số.

**Vai trò:** Giảm nguy cơ **tạo quá nhiều mẫu tổng hợp** (over-smote) so với SMOTE “đến khi cân bằng hoàn toàn”, vẫn cải thiện tín hiệu cho lớp hiếm.

### 2.3. Thứ tự pipeline: `imblearn.pipeline.Pipeline`

**Thứ tự trong code:** `SMOTE` → `preprocess` (`ColumnTransformer` + `StandardScaler`) → `model`.

**Vai trọng:** Khi kết hợp **`GridSearchCV` + `StratifiedKFold`**, mỗi fold chỉ **SMOTE trên phần train của fold đó**; phần validation của fold **không** chứa mẫu synthetic — tránh **lộ thông tin** từ mẫu giả vào đánh giá.

---

## 3. Kiểm định chéo và tìm siêu tham số

### 3.1. `StratifiedKFold`

**Làm gì:** Chia tập huấn luyện thành `CV_SPLITS = 5` fold; mỗi fold giữ **tỷ lệ lớp** gần với toàn tập train.

**Vai trò:** Ước lượng hiệu năng và chọn tham số **ổn định hơn** so với một lần chia val đơn lẻ, đặc biệt khi có lớp hiếm.

### 3.2. `GridSearchCV`

**Làm gì:** Duyệt **tất cả tổ hợp** siêu tham số trong `param_grid` của từng mô hình; với mỗi tổ hợp, chạy CV và ghi điểm.

**Tiêu chí tối ưu (`scoring`):** `f1_macro` — trung bình F1 theo lớp, **không** trọng số theo số mẫu; phù hợp dữ liệu **lệch lớp** hơn so với accuracy thuần.

**Vai trò:** Chọn bộ tham số **tốt nhất theo F1 macro trên CV**, giảm overfitting tay và so sánh công bằng giữa các kiến trúc mô hình trong cùng pipeline.

---

## 4. Thuật toán các mô hình phân loại

Cả ba đều là **bộ phân loại có giám sát**; đầu ra là nhãn lớp trong `{0, 1, 2}`.

### 4.1. `DecisionTreeClassifier` (CART trong sklearn)

**Cơ chế:** Xây **cây nhị phân**; mỗi nút chọn một đặc trưng và ngưỡng để tối đa hóa **giảm độ bẩn** (impurity):

- `criterion="gini"`: chỉ số Gini.
- `criterion="entropy"`: entropy (information gain kiểu entropy).

**Siêu tham số lưới trong dự án:** `max_depth`, `min_samples_split`, `min_samples_leaf`, và `criterion`.

**`class_weight="balanced"`:** Trọng số lớp tỷ lệ nghịch với tần suất — giảm thiên lệch khi tính impurity / split.

**Vai trò:** Baseline phi tuyến, dễ diễn giải; phù hợp kiểm tra dữ liệu và so sánh với ensemble.

### 4.2. `GaussianNB` (Gaussian Naive Bayes)

**Cơ chế:** Định lý Bayes kết hợp giả định **độc lập có điều kiện** giữa đặc trưng khi đã biết lớp; mỗi \(P(x_i \mid y)\) được mô hình hóa bằng **phân phối Gaussian** (mean/variance theo lớp).

**Siêu tham số trong dự án:** `var_smoothing` — làm mịn phương sai, ổn định số học.

**Vai trò:** Mô hình nhanh, ít tham số; kiểm tra giả thuyết “đặc trưng gần độc lập có điều kiện” sau khi đã scale.

### 4.3. `RandomForestClassifier`

**Cơ chế:** **Ensemble** nhiều cây quyết định; mỗi cây huấn luyện trên **bootstrap sample**; khi tách nút chỉ xét **một tập con ngẫu nhiên đặc trưng** — giảm tương quan giữa các cây. Dự đoán: **bỏ phiếu đa số** giữa các cây.

**Siêu tham số lưới trong dự án:** `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`.

**`class_weight="balanced"`:** Cùng mục đích như cây đơn — xử lý mất cân bằng.

**Vai trò:** Thường **ổn định hơn** một cây đơn; khai thác tương tác đặc trưng tốt hơn Naive Bayes trong thực tế.

---

## 5. Đánh giá sau huấn luyện (`evaluate_model`)

Các độ đo được tính bằng sklearn trên nhãn thật và nhãn dự đoán:

| Độ đo | Vai trò |
|--------|--------|
| **Accuracy** | Tỷ lệ dự đoán đúng toàn bộ mẫu — dễ hiểu nhưng có thể **lạc quan** khi lớp đa số chiếm ưu thế. |
| **F1 macro** | Trung bình F1 theo lớp (mỗi lớp một phần đóng góp đều) — **khớp** tiêu chí `GridSearchCV` và phản ánh tốt lớp hiếm. |
| **F1 weighted** | Trung bình F1 có trọng số theo số mẫu mỗi lớp — gần với “tổng thể có tính đến quy mô lớp”. |
| **Classification report** | Precision, recall, F1 và **support** từng lớp; macro/weighted avg. |
| **Confusion matrix** | Ma trận nhầm lẫn (hàng = nhãn thật, cột = nhãn dự đoán trong convention sklearn/notebook). |

**Vai trò:** Báo cáo hiệu năng trên **validation** và **test**; tránh chỉ nhìn một số duy nhất.

---

## 6. Độ quan trọng đặc trưng (sau huấn luyện)

Trong `get_feature_importance`:

- **Cây / rừng:** `feature_importances_` (mức giảm impurity tích lũy, chuẩn hóa).
- **Naive Bayes:** heuristic dựa trên \(\lvert\theta\rvert\) (trung bình trên lớp) để có thứ hạng đặc trưng — **không** phải importance chuẩn của cây.
- **Fallback:** `permutation_importance` — hoán vị từng đặc trưng trên tập kiểm tra và đo **suy giảm** chỉ số; đánh giá **hiệu ứng thực nghiệm** của đặc trưng với mô hình đã huấn luyện.

**Vai trò:** Giải thích và minh họa (biểu đồ), không phải bước huấn luyện tối ưu siêu tham số trong `train_models`.

---

## 7. Huấn luyện lại từ feedback (`06_retrain_from_feedback.ipynb`)

**Luồng dữ liệu:**

1. Đọc `feedback_records.jsonl`: mỗi dòng JSON có `features` và `actual_label`; gán `Diabetes_012` và xây `DataFrame`.
2. **Ghép** `pd.concat([base_df, feedback_df])` với dữ liệu gốc đã qua `read_and_validate_data`.
3. Nếu số dòng feedback **≥ `THRESHOLD`** (trong notebook hiện đặt `20000`), gọi `split_dataset(merged)` rồi **`train_models` y hệt pipeline huấn luyện ban đầu** (SMOTE → scaler → mô hình; `GridSearchCV` + F1 macro).
4. Đánh giá bằng `evaluate_model` trên validation/test mới và lưu JSON (`retrain_results.json`, `retrain_status.json`).

**Vai trò:** Đưa **nhãn thật / hiệu chỉnh từ thực định** vào tập huấn luyện tương lai; **không đổi thuật toán** cốt lõi so với lần train đầu — chỉ đổi **phân phối dữ liệu** và có thể đổi ranh giới quyết định sau khi có thêm mẫu.

---

## 8. Bảng tóm tắt theo giai đoạn

| Giai đoạn | Thành phần chính | Thuật toán / phương pháp | Dùng để làm gì |
|-----------|------------------|--------------------------|----------------|
| Chuẩn bị dữ liệu | `read_and_validate_data` | Kiểm tra schema + loại cột cố định | Đảm bảo đầu vào nhất quán |
| Chia tập | `train_test_split` × 2 + `stratify` | Lấy mẫu ngẫu nhiên có giữ tỷ lệ lớp | Train / val / test không lệch cấu trúc lớp |
| Trong pipeline huấn luyện | SMOTE + `build_smote_strategy` | Oversampling tổng hợp (k-NN + nội suy), mục tiêu tỷ lệ tùy chỉnh | Tăng trọng lớp hiếm **trong train fold** |
| Trong pipeline huấn luyện | `ColumnTransformer` + `StandardScaler` | Chuẩn hóa z-score | Đồng bộ scale; hỗ trợ NB và ổn định số học |
| Chọn tham số | `StratifiedKFold` + `GridSearchCV` | CV có stratify; duyệt lưới; tối ưu `f1_macro` | Chọn siêu tham số ít thiên về lớp đông |
| Mô hình | `DecisionTreeClassifier` | CART (Gini/entropy), `class_weight` | Phân loại phi tuyến, diễn giải được |
| Mô hình | `GaussianNB` | Bayes + Gaussian theo chiều | Phân loại xác suất nhanh |
| Mô hình | `RandomForestClassifier` | Bagging cây + random subspace | Giảm phương sai so với một cây |
| Đánh giá | `evaluate_model` | Accuracy, F1 macro/weighted, report, confusion | Đo hiệu năng đa chiều |
| Phân tích thêm | `get_feature_importance` | Impurity importance / permutation | Giải thích đặc trưng |
| Huấn luyện lại | Notebook 06 | Concat JSONL + cùng `train_models` | Cập nhật mô hình khi đủ feedback |

---

*Tài liệu phản ánh triển khai tại thời điểm biên soạn; nếu `ml_pipeline.py` hoặc notebook thay đổi, nên cập nhật các mục tương ứng.*
