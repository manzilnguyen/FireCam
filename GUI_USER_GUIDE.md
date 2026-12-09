# HƯỚNG DẪN VẬN HÀNH GIAO DIỆN GIÁM SÁT CHÁY & KHÓI CÔNG NGHIỆP
## Topic #29: Industrial Fire and Smoke Surveillance System (YOLOv8 + TCF)
**Nhóm thực hiện (Group 08):** Nguyễn Đức Mạnh, Nguyễn Văn An  
**Giảng viên hướng dẫn:** TS. Ngô Hữu Huy — Khoa Công nghệ Thông tin, Đại học CNTT & TT (ICTU / IIT)

---

### 1. Giới thiệu tổng quan
Hệ thống cung cấp **2 giao diện chuẩn công nghiệp** chuyên nghiệp, trực quan và tối ưu cho giám sát an toàn nhà xưởng theo chuẩn SCADA:
1. **Streamlit Industrial Safety Console (`app.py`)**: Giao diện Dashboard Cyber-Dark cao cấp, hỗ trợ luồng camera trực tiếp, đồng hồ đo telemetry real-time, bộ lọc nhất quán thời gian (TCF) chống báo động giả và xuất nhật ký sự cố SCADA định dạng CSV.
2. **Gradio Web Demonstration Hub (`src/app_gradio.py`)**: Giao diện web linh hoạt, có thể chạy cục bộ hoặc tạo link chia sẻ online công khai (`--share`) chỉ với một lệnh, rất thuận tiện để gửi cho giảng viên hoặc hội đồng đánh giá trực tiếp qua trình duyệt/điện thoại.

---

### 2. Các nguồn dữ liệu đầu vào được hỗ trợ (Input Modes)
Cả hai giao diện đều hỗ trợ đầy đủ 4 chế độ đầu vào:
- **🌐 Link YouTube Trực tiếp:** Nhập link video YouTube hoặc luồng camera CCTV trực tuyến (hệ thống tự động phân tích và tải buffer stream qua `yt-dlp`).
- **📹 Tải lên Video từ máy tính:** Kéo thả tệp video định dạng `.mp4`, `.avi`, `.mov`, `.mkv`.
- **🎯 Bộ kịch bản mẫu công nghiệp (Preset Benchmarks):** Tích hợp sẵn 5 mẫu video và hình ảnh thực tế từ bộ dữ liệu D-Fire, gồm cả kịch bản cháy thật và kịch bản nhiễu công nghiệp khó (hơi nước lò hơi, tia lửa hàn điện, phản chiếu ánh sáng mái tôn).
- **🖼️ Kiểm định hình ảnh đơn lẻ:** Tải ảnh chụp hiện trường để quét tức thời các điểm cháy/khói.

---

### 3. Công nghệ & Thuật toán tích hợp
- **Mô hình cốt lõi:** YOLOv8s (11.14M tham số) và YOLOv8n (3.01M tham số) huấn luyện tối ưu trên bộ dữ liệu D-Fire.
- **Ngưỡng nhạy kép (Dual Adaptive Thresholds):** 
  - Ngưỡng ngọn lửa: $\tau_{\text{fire}} = 0.35$ (bắt nhạy các đốm lửa bùng phát sớm).
  - Ngưỡng khói: $\tau_{\text{smoke}} = 0.42$ (ngăn chặn báo động nhầm từ sương mù/hơi nước).
- **Bộ lọc nhất quán thời gian (Temporal Consistency Filter - TCF):**
  - Cửa sổ trượt: $W = 10$ frames.
  - Ngưỡng tồn tại liên tục: $K = 7$ frames ($IoU \ge 0.30$).
  - **Cơ chế:** Các hiện tượng chớp lóe như tia hồ quang hàn (1-2 frames) hoặc hơi xả van áp suất sẽ bị triệt tiêu hoàn toàn, giảm 93.3% báo động giả.
- **HUD hiển thị chuẩn công nghiệp:**
  - Viền đỏ rực (Crimson Red) cho ngọn lửa (`Fire`).
  - Viền xanh ngọc (Vibrant Cyan) cho cột khói (`Smoke`).
  - Thanh trạng thái giám sát: `NORMAL` (Xanh lá), `WARNING` (Hổ phách), `CRITICAL ALARM` (Đỏ nhấp nháy).

---

### 4. Hướng dẫn khởi chạy

#### 4.1. Khởi chạy Giao diện Streamlit (Khuyên dùng cho thuyết trình chính)
Mở terminal PowerShell tại thư mục dự án `D:\Project_AI_Mr.Huy` và chạy:
```powershell
streamlit run app.py
```
> Trình duyệt sẽ tự động mở tại địa chỉ: `http://localhost:8501`

#### 4.2. Khởi chạy Giao diện Gradio (Hỗ trợ chia sẻ link online)
- **Chạy cục bộ:**
  ```powershell
  python src/app_gradio.py
  ```
  > Truy cập tại: `http://localhost:7860`

- **Chạy và tạo Public Link (Gradio Live Share) để gửi thầy xem trực tiếp:**
  ```powershell
  python src/app_gradio.py --share
  ```
  > Hệ thống sẽ tạo một đường link dạng: `https://xxxx.gradio.live` có hiệu lực công khai qua internet.

---

### 5. Cấu trúc thư mục liên quan
- [app.py](file:///d:/Project_AI_Mr.Huy/app.py): Ứng dụng Streamlit Dashboard.
- [src/app_gradio.py](file:///d:/Project_AI_Mr.Huy/src/app_gradio.py): Ứng dụng Gradio Web App.
- [src/surveillance_pipeline.py](file:///d:/Project_AI_Mr.Huy/src/surveillance_pipeline.py): Pipeline xử lý video, TCF, HUD overlay và tích hợp `yt-dlp`.
- [samples/](file:///d:/Project_AI_Mr.Huy/samples): Thư mục chứa các tệp video và hình ảnh thử nghiệm mẫu chuẩn D-Fire.
- [weights/](file:///d:/Project_AI_Mr.Huy/weights): Nơi đặt tệp trọng số huấn luyện `best.pt` sau khi tải về từ Kaggle.
