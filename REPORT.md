# Hệ thống Đếm Phương Tiện & Cảnh Báo Giao Thông (Traffic Vehicle Monitor)

## 1. Ý tưởng

Ứng dụng hỗ trợ người vận hành hoặc giám sát giao thông tại nút giao/tuyến đường đếm tự động 7 loại phương tiện (`ambulance`, `army vehicle`, `auto rickshaw`, `bicycle`, `bus`, `car`, `garbagevan`) từ ảnh hoặc video. Ngoài việc vẽ khung nhận diện, app tự động phát cảnh báo khi xuất hiện xe ưu tiên (`ambulance`, `army vehicle`) hoặc khi mật độ phương tiện vượt ngưỡng cho phép. Mục tiêu trên dữ liệu chưa thấy: `mAP50 >= 0.65` và ưu tiên hạn chế bỏ sót xe ưu tiên (`Recall >= 0.60`).

## 2. Dữ liệu (data card)

- **Nguồn dữ liệu:** Tuyển chọn từ bộ [Vehicle Detection Image Dataset trên Kaggle](https://www.kaggle.com/datasets/pkdarabi/vehicle-detection-image-dataset/data) (kiểm tra lại mục License trên trang Kaggle), kết hợp tuyển chọn/rà soát nhãn cho tập `test`.
- **Số lượng & các lớp:** Tổng cộng `359` ảnh gồm 7 lớp phương tiện (`ambulance`, `army vehicle`, `auto rickshaw`, `bicycle`, `bus`, `car`, `garbagevan`).
- **Gán nhãn & rà soát:** Nhãn gốc theo định dạng YOLO từ bộ dữ liệu đã tuyển chọn, rà soát lại nhãn tập `test` và loại bỏ `test/labels.cache` trước khi đánh giá.
- **Cách chia train / val / test:** `train` (`250` ảnh), `val` (`70` ảnh), `test` (`39` ảnh). Tập `test` được tách riêng khỏi `train` và `val` ngay từ đầu và chỉ dùng một lần sau khi chốt mô hình và ngưỡng để tránh rò rỉ dữ liệu.
- **Riêng tư & bản quyền:** Ảnh giao thông công cộng lấy từ bộ dữ liệu chia sẻ trên Kaggle; không đưa thêm ảnh chứa thông tin nhận diện cá nhân ngoài bộ dữ liệu công khai.

## 3. Model và train

- **Bài toán & mô hình:** Object Detection sử dụng kiến trúc `YOLOv8n` (`yolov8n.pt`, pretrained trên COCO, fine-tune 7 lớp phương tiện giao thông). Chọn `yolov8n` vì kích thước nhẹ, suy luận nhanh, phù hợp triển khai app và dung lượng trọng số nhỏ hơn giới hạn 50 MB.
- **Cấu hình huấn luyện (theo `args.yaml`):** `imgsz=640`, `epochs=30`, `batch=16`, `optimizer=auto`, augmentation gồm `mosaic=1.0` (tắt 10 epoch cuối `close_mosaic=10`), `fliplr=0.5`, `scale=0.5`, `translate=0.1`, `erasing=0.4`, `hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`.
- **Môi trường & thời gian train:** Train trên Google Colab (`/content/dataset/data.yaml`), tổng thời gian `189.2 giây` (~3.15 phút) cho 30 epochs.
- **Kết quả trên tập val (từ log train):** Ở epoch 28–30, `mAP50(B)` đạt `0.7004` (epoch 28) và `0.6974` (epoch 30); `Precision(B) = 0.8143`, `Recall(B) = 0.5960`, `mAP50-95(B) = 0.4639` tại epoch 30.
- **File log & trọng số:**
  - Log huấn luyện: [docs/train-log.csv](docs/train-log.csv)
  - Biểu đồ huấn luyện & ma trận nhầm lẫn: `yolo_traffic_runs/exp_traffic_vehicles/results.png`, `yolo_traffic_runs/exp_traffic_vehicles/confusion_matrix.png` (hoặc chép sang `docs/`)
  - Trọng số & ngưỡng: `models/final.pt` (chép từ `best.pt`), ngưỡng mặc định lưu tại [models/conf.txt](models/conf.txt) (`0.35`).

## 4. Đo trung thực

- Kết quả test: mAP50 = 0.1962 (Precision = 0.3514, Recall = 0.7004, mAP50-95 = 0.1460)
- Số ảnh test: `39` ảnh, ngưỡng confidence đã chốt: `0.35` ([models/conf.txt](models/conf.txt)).
- File log đo test: [docs/test-metrics.txt](docs/test-metrics.txt)

### Phân tích lỗi trên tập test

- **Nhận xét tổng quan:** Model đạt `Recall = 0.7004` (vượt mục tiêu `>= 0.60`, ít bỏ sót phương tiện), nhưng `Precision = 0.3514` và `mAP50 = 0.1962` giảm mạnh so với tập val (`0.6974`). Nguyên nhân chính là sự mất cân bằng lớp trong dữ liệu huấn luyện (lớp `ambulance` chiếm tỷ lệ lớn và nhầm lẫn nhiều với nền/xe thường) và hiện tượng nhận nhầm biển số xe thành `army vehicle`.
- **Lỗi 1 — Nhận nhầm ô tô con thành `ambulance` và biển số thành `army vehicle` (`00 (8).jpg`):**
  ![Lỗi 1: nhận nhầm ô tô con thành ambulance và biển số thành army vehicle](docs/error1.jpg)
  Hai xe ô tô con (màu bạc và xanh đậm) bị gán nhầm nhãn `ambulance` với độ tin cậy cao (`0.96` và `0.95`), trong khi biển số của xe bạc bị nhận nhầm thành `army vehicle` (`0.76`). Nguyên nhân do lớp `ambulance` chiếm đa số trong tập train khiến model có xu hướng dự đoán thiên lệch về `ambulance` cho mọi thân xe 4 bánh.
- **Lỗi 2 — Trùng lặp nhãn trên xe cứu thương và nhận nhầm xe phía trước (`00 (19).jpg`):**
  ![Lỗi 2: nhận nhầm biển số và các ô tô xung quanh thành ambulance](docs/error2.jpg)
  Xe cứu thương bên trái được nhận diện đúng (`ambulance 0.91`), nhưng vùng biển số phía sau lại bị tách thành một box `army vehicle` (`0.78`). Ngoài ra, các ô tô con và xe máy phía trước đều bị gán nhầm thành `ambulance` (`0.83–0.94`) và `bicycle`.
- **Lỗi 3 — Nhận nhầm xe SUV, xe máy và biển số (`00 (20).jpg`):**
  ![Lỗi 3: nhận nhầm SUV thành ambulance và xe máy thành bicycle](docs/error3.jpg)
  Xe SUV màu đen ở giữa bị nhận nhầm thành `ambulance` (`0.96`), biển số bị nhận nhầm thành `army vehicle` (`0.42`), các ô tô xung quanh bị gán nhãn `ambulance` (`0.57–0.86`) và người đi xe máy bên phải bị nhận nhầm thành `bicycle` (`0.77`) do trong bộ 7 lớp không có lớp `motorbike`.
- **Giới hạn của phép đo:** Tập dữ liệu huấn luyện mất cân bằng giữa các lớp (theo `confusion_matrix.png`, lớp `ambulance` có lượng mẫu áp đảo so với `bus`, `car`, `garbagevan`) và thiếu lớp `motorbike`, dẫn đến nhiều dự đoán dương tính giả (false positive) trên tập test.

## 5. App

- **Mã nguồn:** [src/app.py](src/app.py) (xây dựng bằng Streamlit + Ultralytics YOLO + OpenCV).
- **Chức năng chính (làm nhiều hơn vẽ bounding box):**
  1. Đếm số lượng từng loại phương tiện trên ảnh hoặc từng khung hình video.
  2. Cảnh báo xe ưu tiên ngay khi phát hiện `ambulance` hoặc `army vehicle`.
  3. Cảnh báo mật độ giao thông cao khi tổng số phương tiện trên khung hình vượt ngưỡng cấu hình (mặc định 8 xe).
  4. Bộ lọc chống nháy cảnh báo trên video (chỉ kích hoạt cảnh báo khi điều kiện duy trì liên tiếp `N` frame, mặc định 3 frame).
- **Demo:** ![Giao diện chạy thử app đếm phương tiện và cảnh báo](docs/demo.png)

## 6. Thử nghiệm thêm (tuỳ chọn)

Chưa thực hiện thử nghiệm thêm ngoài cấu hình fine-tune `YOLOv8n` trên.

## 7. Hạn chế và bước tiếp

- **Hạn chế ngoài thực tế:** Dữ liệu huấn luyện có độ mất cân bằng giữa các lớp (như `confusion_matrix.png` cho thấy `ambulance` có nhiều mẫu hơn hẳn `bus`, `auto rickshaw` hay `garbagevan`), và tỉ lệ nhầm với `background` còn cao. Khi gặp điều kiện thiếu sáng, mưa lớn hoặc góc camera quá cao/bị che khuất, độ nhạy (`Recall`) sẽ giảm.
- **Nếu có thêm 1 tuần:** Bổ sung thêm ảnh tự chụp vào ban đêm/giờ cao điểm cho các lớp ít mẫu (`bus`, `garbagevan`, `auto rickshaw`), thử nghiệm `YOLOv8s` hoặc tăng độ phân giải `imgsz=960` để cải thiện nhận diện xe ở xa, và tích hợp tracking (ByteTrack) để đếm lượt xe đi qua vạch mà không bị đếm trùng giữa các frame.

## 8. Cách chạy lại

1. Cài đặt thư viện (khuyên dùng môi trường Python riêng):

```sh
pip install -r requirements.txt
```

2. Chạy đo đánh giá trên tập test:

```sh
python src/eval_test.py --data data.yaml
```

3. Khởi chạy ứng dụng web Streamlit:

```sh
streamlit run src/app.py
```
