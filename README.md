# Heart Disease Data Mining - Java / Weka

Đã đối chiếu với `Project Assignment.2026.pdf` (IT160IU, Fall 2026). Dự án dùng Java 17, Weka 3.8.6 và SMOTE 1.0.3; Maven quản lý toàn bộ dependency, không cần đường dẫn Weka trên Windows hoặc ứng dụng Weka cài sẵn.

## Chạy ngay

File JAR đã build nằm trong `target/heart-disease-mining-1.0.0.jar`.

```sh
./run.sh heart_disease.csv output
# Tương đương, dùng được trên Windows/macOS/Linux:
java -jar target/heart-disease-mining-1.0.0.jar heart_disease.csv output
```

Chương trình chạy Naive Bayes, Random Forest và biến thể Random Forest + chọn thuộc tính + cân bằng lớp. Mỗi phương án được đánh giá bằng stratified 10-fold CV, seed 1, rồi huấn luyện lại trên toàn bộ dữ liệu train để lưu model.

Build lại và chạy kiểm thử (lần đầu cần Internet; Maven Wrapper tự tải Maven):

```sh
./mvnw clean package
# Windows:
# mvnw.cmd clean package
```

Mở thư mục gốc chứa `pom.xml` bằng VS Code; nếu Java vẫn báo lỗi đường dẫn cũ, chạy `Java: Clean Java Language Server Workspace` rồi tải lại cửa sổ. Eclipse: import dưới dạng Existing Maven Project.

## File train/test riêng

```sh
./run.sh "/duong dan/train.csv" "/duong dan/ket qua" "/duong dan/test.csv"
# Tên target khác (ví dụ label); dùng - nếu không có test riêng:
./run.sh train.arff output test.arff label
./run.sh train.arff output - label
```

Đường dẫn tương đối được tính theo thư mục hiện tại khi chạy lệnh, không phải thư mục chứa JAR. Tên mặc định của target là `Heart Disease Status`; target cần là nominal, có ít nhất hai lớp. Mỗi lớp cần ít nhất 10 dòng có nhãn sau loại dòng trùng/thiếu nhãn để chạy 10-fold phân tầng.

Test được ánh xạ về schema train theo tên cột và tên giá trị nominal, kể cả khi thứ tự các cột/nhãn khác nhau. Thiếu cột, khác kiểu dữ liệu hoặc category chưa thấy sẽ báo lỗi rõ ràng. File test cần nhãn để tính metric; dòng thiếu nhãn không tham gia metric. Dòng trùng hoàn toàn với train bị từ chối để tránh đánh giá trên dữ liệu đã học. Kiểm tra này không thay thế việc chia tập theo bệnh nhân nếu dữ liệu thực có nhiều dòng cho cùng người.

CV chỉ dùng file train; file test riêng không tham gia chọn thuộc tính, điền thiếu hay cân bằng lớp. Không có đánh giá holdout thực tế trong kết quả đi kèm vì dataset ban đầu chưa có test độc lập.

## Đầu ra và ý nghĩa

- `output/training.arff`: dữ liệu sau loại trùng và loại nhãn thiếu; vẫn giữ predictor thiếu để xử lý trong từng fold.
- `output/analysis.txt`: thống kê dữ liệu và phân bố lớp.
- `output/comparison.csv`: so sánh accuracy, precision/recall/F1 có trọng số, AUC, balanced accuracy, macro F1, thời gian.
- `output/*_evaluation.txt`: confusion matrix, metric theo lớp, tổng thời gian huấn luyện/dự đoán của 10 fold và thời gian huấn luyện model cuối. Thời gian dự đoán bao gồm cập nhật thống kê đánh giá.
- `output/*.model`: model nhị phân, gồm classifier, tiền xử lý đã học và schema gốc; đọc bằng `ModelBundle`/`Predict`, không phải một classifier trần trong Weka GUI.
- `output/apriori.txt`: 50 luật kết hợp đã chạy trên dữ liệu hiện tại.
- `output/pdf/report.pdf`: bản báo cáo kỹ thuật dựa trên kết quả chạy; cần bổ sung tên/MSSV và phần đóng góp nhóm trước khi nộp.

`?` trong báo cáo Weka hoặc `NaN` trong CSV có nghĩa metric không xác định, chẳng hạn precision khi không dự đoán dòng nào thuộc một lớp. Macro F1 được tính riêng từ confusion matrix, dùng 0 nếu mẫu số bằng 0. Balanced accuracy là trung bình recall các lớp có nhãn.

## Dự đoán bằng model đã lưu

```sh
java -cp target/heart-disease-mining-1.0.0.jar project.Predict \
  output/RANDOMFOREST.model input.arff output/predictions.csv
```

Giữ cột target trong input; nếu chưa biết nhãn, dùng `?` trong ARFF với khai báo nominal gốc, ví dụ `@attribute 'Heart Disease Status' {No,Yes}`. Khi một cột CSV toàn giá trị trống, CSVLoader có thể suy luận sai kiểu; dùng ARFF để giữ schema. File dự đoán trả nhãn và xác suất của nhãn được chọn. Xác suất của biến thể cân bằng lớp chưa được hiệu chỉnh theo tỷ lệ lớp gốc.

## Tiền xử lý và Apriori

```sh
# Bản clean dùng để khảo sát và báo cáo:
java -cp target/heart-disease-mining-1.0.0.jar project.Main heart_disease.csv output/cleaned
# Chuyển đổi CSV sang ARFF, không thay đổi dữ liệu:
java -cp target/heart-disease-mining-1.0.0.jar project.CSVtoARFF heart_disease.csv output/raw.arff
# Luật kết hợp:
java -cp target/heart-disease-mining-1.0.0.jar project.MainAppriori heart_disease.csv > output/apriori.txt
```

**Dùng dữ liệu gốc với `Main1`; không dùng bản đã điền thiếu/chọn thuộc tính/lấy mẫu toàn cục để báo cáo CV.** `Main` chỉ tạo bản clean phục vụ khảo sát. Trong mô hình, `ReplaceMissingValues` học mean/mode từ training fold; biến thể thử nghiệm chọn tối đa 11 predictor bằng Information Gain, sau đó lấy mẫu có hoàn lại chỉ trên training fold. Không tự thay các giá trị số cực trị hợp lệ bằng median như code cũ.

Apriori rời rạc hóa thuộc tính số thành 5 bin, yêu cầu 50 luật, confidence tối thiểu 0.6, cận dưới support 0.05. Weka giảm support dần để tìm đủ luật; xem support thực tế trong output. Đây là association rule mining, không phải khai phá chuỗi theo thời gian. Theo xác nhận của bạn, giảng viên chấp nhận Apriori cho phần này. Dataset hiện không chứa ID chuỗi hoặc timestamp; không tạo thứ tự giả cho các bệnh nhân.

## Đối chiếu đề và các lỗi đã sửa

| Yêu cầu / lỗi | Trạng thái sau sửa |
|---|---|
| Step 1: làm sạch và phân tích | Loại trùng/nhãn thiếu; thống kê trước/sau; điền predictor thiếu trong từng fold |
| Xác định target, tạo train/test | Chỉ định target bằng tên; 10-fold phân tầng; nhận test độc lập từ CLI |
| Step 2: dùng Weka, đầu vào ARFF | Weka qua Maven; xuất rồi đọc lại ARFF; Naive Bayes |
| Step 3: thuật toán/giải pháp khác | Random Forest và thử nghiệm chọn thuộc tính + resampling; không khẳng định luôn cải thiện |
| Step 4: 10-fold, so sánh, thời gian | Cùng folds/seed; metric theo lớp và tổng hợp; thời gian build/predict; báo cáo kỹ thuật |
| Lưu binary theo tên thuật toán | `NAIVEBAYES.model`, `RANDOMFOREST.model`, `RANDOMFOREST_SELECTED_BALANCED.model` |
| Đường dẫn tuyệt đối/tương đối | Hỗ trợ train/test riêng, cả đường dẫn có khoảng trắng; tự tạo thư mục output |
| Apriori / sequence mining | Giữ Apriori theo xác nhận giảng viên; sửa nhãn mô tả thuật toán |
| Thư viện Windows / thiếu SMOTE, MTJ | `pom.xml`, Maven Wrapper và JAR có dependency; bỏ đường dẫn `C:/...` |
| Rò rỉ dữ liệu | Không học preprocessing hoặc resample trên toàn bộ dữ liệu trước CV |
| `percentage` bị bỏ qua | Gọi `setSampleSizePercent`, kiểm tra percentage/bias |
| Class index bị ép về cột cuối | Dùng tên target; giữ class index qua tiền xử lý và test |
| In "sau làm sạch" trước khi làm sạch | Báo cáo riêng đúng thời điểm |
| Số fold / thiếu mẫu lớp thiểu số | Kiểm tra trước đánh giá; dừng bằng thông báo lỗi |
| Chọn cứng 11 thuộc tính | Dùng tối đa số predictor hiện có, không tính target |
| Cấu trúc nộp, thông tin thành viên | Cần điền tên/MSSV, đóng góp nhóm; sắp vào `MemberIDs_Names/report.pdf` và `code/` trước nộp |

## Nhận xét kết quả hiện tại

10.000 dòng, 20 predictor, target `No=8.000`, `Yes=2.000`; baseline luôn đoán No đã đạt 80%. Naive Bayes và Random Forest đều đạt 80% nhưng recall lớp Yes bằng 0; AUC xấp xỉ 0.5. Biến thể chọn thuộc tính/cân bằng đạt 62.12%, recall Yes 30.3%, balanced accuracy 50.1875%. Không có bằng chứng về cải thiện năng lực phân biệt rõ rệt trong lần chạy này. Cần nhận xét hạn chế này trong bài, không dùng accuracy đơn lẻ để kết luận mô hình tốt.

Đã kiểm tra: 8 JUnit tests; chạy trọn bộ trên 10.000 dòng; chạy Apriori; đọc lại model và dự đoán; test CLI với train/test riêng, target không ở cột cuối, đảo thứ tự nominal/cột, và đường dẫn có khoảng trắng. Thử nghiệm train/test nhỏ là dữ liệu tổng hợp để kiểm tra code, không dùng làm kết quả thực nghiệm của bài.

Tham khảo: đề bài PDF được cung cấp; [Weka Java API guide](https://waikato.github.io/weka-wiki/use_weka_in_your_java_code/); [FilteredClassifier](https://weka.sourceforge.io/doc.stable/weka/classifiers/meta/FilteredClassifier.html); [Apriori](https://weka.sourceforge.io/doc.stable/weka/associations/Apriori.html).

Tạo lại PDF (Python + `reportlab`): `python3 scripts/generate_report.py`. Script này dành cho thí nghiệm của dataset đi kèm; cần cập nhật phần nhận xét nếu đổi dataset hoặc phương pháp.
# Data-Mining-Final-Project-
