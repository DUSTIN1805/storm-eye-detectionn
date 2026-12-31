# storm-eye-detectionn
AI-based Tropical Cyclone Eye Detection for Satellite Imagery – VinSpace Project
 phát hiện mắt bão từ ảnh RGB của SAT-6

Chương trình nhận một thư mục ảnh vệ tinh, tìm mắt bão trong từng ảnh, rồi in và ghi ra **vị trí tâm mắt (pixel)** và, nếu có đủ dữ liệu vệ tinh đi kèm, **vĩ độ / kinh độ**.

> **Trạng thái: bản thử nghiệm.** Mọi số liệu dưới đây đo trên ảnh mô phỏng hoặc ảnh NASA / VinSpace gửi mẫu, **chưa có ảnh SAT-6 thật, chưa chạy trên Jetson**. Mỗi mục đều ghi rõ cái gì đã kiểm chứng, cái gì chưa.

---
## 0. Vận hành 

---Các bước vận hành---


1.Chuẩn bị máy: tạo môi trường ảo, chạy pip install -r requirements.txt. Gói chạy bằng ONNX nên không cần PyTorch.

2.Giải nén storm_detect.zip.

3.Chuẩn bị thư mục ảnh: ảnh SAT-6 phải đúng 5328 × 4608 px. Ảnh 12-bit chia 16. Muốn có lat/lon thì mỗi ảnh đi kèm một file .json cùng tên.

4.Chạy: python main.py anh_vao.

5.Đọc kết quả: mỗi ảnh ra SUCCESS, NOT DETECTED hoặc ERROR. Kết quả cũng được ghi vào results.json.

6.Kiểm tra mã thoát: 0 là xong hết, 1 là có ít nhất một ảnh lỗi.

7.Thử nghiệm nhận: bốn ảnh thử và kết quả mong đợi (có bão + đủ metadata, thiếu metadata, không bão, file hỏng). Đây là kết quả thật từ Ô 30.

8.Bảng sự cố thường gặp, cách đổi ngưỡng và danh sách kiểm trước khi giao VinSpace.


## 1. Công dụng


Mẫu kết quả:

```
STORM DETECTION: SUCCESS
Satellite: SAT-6
Eye center pixel: (3054.0, 1860.5)
Latitude: 26.570169°
Longitude: -77.095983°
Timestamp: 2019-09-01 18:38 UTC
Confidence: 88%
Cảnh báo: toạ độ TẠM TÍNH: quy ước góc và méo ống kính chưa được xác nhận
```

Thiếu dữ liệu định vị thì chương trình **không đoán toạ độ**, mà in `KHÔNG XÁC ĐỊNH` và liệt kê phần thiếu.

---

## 2. Cách hoạt động

```
ảnh (JPEG/PNG/TIFF/FITS)
   │  đọc, đưa về 8-bit (12-bit: chia 16)
   ▼
đổi về thang ~1 km/pixel, chuẩn hoá độ sáng, đệm cho chia hết 32
   ▼
mô hình CNN (ONNX) ──► heatmap vị trí tâm mắt + điểm tin cậy
   │  điểm >= ngưỡng ?
   ├── không ──► NOT DETECTED
   ▼ có
pixel trên ảnh thu nhỏ ──► pixel trên ảnh gốc 5328 × 4608
   ▼
có metadata vệ tinh? ──► kẻ tia từ camera qua pixel xuống mặt đất (WGS-84) ──► lat/lon
   └── thiếu ──► KHÔNG XÁC ĐỊNH + danh sách phần thiếu
   ▼
in ra màn hình + ghi results.json
```

**AI chỉ làm một việc:** tìm mắt bão trong ảnh (ra pixel). Việc đổi pixel sang lat/lon là **công thức hình học**, không phải AI, và cần vị trí, độ cao, góc nghiêng và thời điểm chụp của vệ tinh.

---

## 3. Phương pháp

### 3.1 Dữ liệu train

| Nguồn | Nội dung | Trạng thái |
|---|---|---|
| NASA GIBS, VIIRS true colour (250 m/px) | Ảnh RGB quanh các bão từ 90 kt trở lên, cắt khung đúng diện tích SAT-6. Nhãn: **bấm tay** tâm mắt | Đã dùng để train v1–v3 |
| Himawari-8/9 (băng 3, 1 km/px, AWS) | Ảnh xám, dùng ở giai đoạn đầu để dựng quy trình | Không còn là dữ liệu train chính |
| Ảnh không có bão | 80 ảnh biển, đất liền, mây thường, cách mọi cơn bão ít nhất 1.500 km | Dùng để dạy mô hình không báo bừa |
| **Ảnh mẫu VinSpace gửi** | 526 ảnh kèm nhãn YOLO (khung quanh mắt). File nhãn rỗng = không có mắt (VinSpace xác nhận) | Mới dùng để **chấm** v3, **chưa** dùng để train |

Vị trí bão lấy từ IBTrACS (NOAA).

### 3.2 Mô hình

- Kiến trúc: ResNet-18 (học sẵn) với đầu ra là bản đồ nhiệt vị trí tâm mắt và điểm tin cậy.
- Khi train, **cắt khung SAT-6 ở vị trí ngẫu nhiên** trong ảnh lớn, xoay, lật, đổi sáng và màu, để mô hình không học mẹo "mắt luôn ở giữa ảnh".
- **Chia train / val / test theo cơn bão**, một bão chỉ nằm ở một tập, có kiểm tra rò rỉ.
- Xuất sang ONNX để chạy không cần PyTorch.

### 3.3 Cách mô hình tìm tâm mắt (heatmap)

Mô hình **không vẽ khung** quanh mắt bão. Nó trả lời hai câu hỏi: ảnh có mắt không (độ tin cậy bao nhiêu), và nếu có thì tâm mắt ở pixel nào. Không đo kích thước mắt, không đo sức gió.

**Bản đồ nhiệt (heatmap).** Thay vì bắt mô hình nói thẳng "tâm ở (x, y)", mô hình tô sáng một bản đồ nhỏ phủ lên ảnh: chỗ nào càng giống tâm mắt thì càng sáng.

```
ảnh vào (3 × 448 × 512)            bản đồ nhiệt
┌──────────────────┐               ┌──────────────────┐
│   xoáy bão       │               │        ░░        │
│     ◎ (mắt)      │   ───────►    │       ▒██▒       │  ← ô sáng nhất = tâm mắt
│                  │   ResNet-18   │        ░░        │     độ sáng = độ tin cậy
└──────────────────┘               └──────────────────┘
```

Chương trình lấy ô sáng nhất làm vị trí, lấy độ sáng của ô đó làm độ tin cậy (0 đến 1). Độ sáng thấp hơn ngưỡng thì in `NOT DETECTED`. Ảnh không có mắt thì bản đồ gần như tối đều.

**Các bước trên một ảnh:**

| Bước | Việc làm |
|---|---|
| 1 | Đọc ảnh 5328 × 4608 px (102,8 m/px), đưa về 8-bit |
| 2 | Thu nhỏ về khoảng 1 km/px, chuẩn hoá độ sáng, đệm cho chia hết 32 |
| 3 | Đưa qua ResNet-18 để lấy đặc trưng (vòng xoáy, vùng tối giữa xoáy, vân mây) |
| 4 | Hai đầu ra: `heatmap` (chỗ nào là tâm) và `offset` (xê dịch nhỏ trong ô) |
| 5 | Lấy ô sáng nhất trên `heatmap`, cộng `offset` để tinh chỉnh vị trí |
| 6 | Đổi về pixel trên ảnh gốc (nhân ngược tỉ lệ thu nhỏ) |
| 7 | So độ sáng với ngưỡng: đạt thì `SUCCESS`, không thì `NOT DETECTED` |

**Vì sao có `offset`:** bản đồ nhiệt nhỏ hơn ảnh vào nhiều lần, nên mỗi ô ứng với vài km. Chỉ lấy ô sáng nhất thì vị trí lệch tới cỡ một ô. `offset` cho biết tâm nằm lệch bao nhiêu bên trong ô đó. Tỉ lệ thu nhỏ của bản đồ nhiệt (dự kiến khoảng 4 lần) **[KIỂM TRA]** trong file Ô 22.

**Cách học:**

- **Nhãn:** mỗi ảnh một cú bấm vào tâm mắt (công cụ bấm ở Ô 20 và Ô 26). Ảnh không thấy mắt hoặc không có bão thì không có điểm nào.
- **Đáp án mẫu:** từ cú bấm, dựng một chấm sáng mờ dần ra xung quanh (hình quả chuông). Dùng chấm mờ thay vì một điểm duy nhất vì lệch vài km vẫn nên được coi là "gần đúng". Ảnh không có mắt thì đáp án là bản đồ tối hoàn toàn. Độ rộng chấm sáng và loại loss chính xác **[KIỂM TRA]** trong Ô 22.
- **Chấm điểm sai (loss):** so bản đồ nhiệt mô hình đoán với đáp án, chỉnh trọng số theo hướng giảm sai, lặp lại nhiều lần. `offset` có loss riêng.
- **Cắt khung ngẫu nhiên:** mỗi lần train cắt khung 548 × 474 km ở vị trí bất kỳ trong ảnh lớn. Nếu luôn cắt đúng giữa bão, mô hình chỉ cần học "mắt nằm giữa ảnh" mà không biết tìm thật.
- **Xoay, lật, đổi sáng, đổi màu:** để mô hình không phụ thuộc hướng quét hay màu của một nguồn ảnh.
- **ResNet-18 học sẵn:** mạng đã học từ nhiều ảnh thường, nên chỉ cần học thêm "mắt bão trông thế nào" từ vài trăm ảnh của dự án.
- **Ảnh không có bão và bão không thấy mắt:** để mô hình học khi nào **không** được báo.

**Độ tin cậy và ngưỡng.** Độ tin cậy là độ sáng của đỉnh, **không phải xác suất thật** (0,9 không có nghĩa là đúng 90% số lần). Ngưỡng càng thấp thì bắt được nhiều mắt hơn nhưng báo nhầm nhiều hơn; ngưỡng càng cao thì ít báo nhầm nhưng bỏ sót nhiều hơn. Ví dụ trên val (Ô 28): ngưỡng 0,30 bắt 25/26 ảnh có mắt nhưng có 1 ảnh không bão bị báo nhầm, nên ngưỡng được nâng lên 0,40. Ngưỡng chọn trên chính val nên số này lạc quan. Ngưỡng đang dùng trong gói: **[KIỂM TRA]** trong file cấu hình.

### 3.4 So sánh với YOLO (phát hiện vật thể)

**Chương trình này không phải YOLO.** Nó gần với CenterNet, nhưng bỏ phần đo kích thước.

| | YOLO / phát hiện vật thể | Heatmap (đang dùng) |
|---|---|---|
| Đầu ra | Khung chữ nhật + loại + độ tin cậy | Một điểm + độ tin cậy |
| Nhãn cần có | Phải vẽ khung | Một cú bấm |
| Biết kích thước mắt | Có (qua khung) | Không |
| Nhiều vật thể trong một ảnh | Làm được | Chỉ lấy một đỉnh cao nhất |
| Hợp với bài toán | Nếu cần khung hoặc kích thước | Nếu chỉ cần tâm |

**Vì sao chọn heatmap:** bài toán chỉ cần tâm mắt, nên bấm một điểm nhanh hơn vẽ khung nhiều, và mô hình nhỏ chạy nhẹ.

**Khi nào nên cân nhắc YOLO:** VinSpace gửi nhãn dạng khung YOLO. Dự án đang lấy **tâm của khung** làm tâm mắt, mà tâm khung lệch vài km so với tâm mắt thật nên nhãn có sai số riêng. Nếu VinSpace muốn đầu ra là khung, hoặc chấm điểm theo khung, YOLO sẽ khớp hơn.

**Chưa kiểm chứng:** chưa từng so hai cách trên cùng dữ liệu, nên chưa thể nói cách nào chính xác hơn. Bước thử hợp lý là train một mô hình YOLO nhỏ trên bộ ảnh VinSpace rồi so với heatmap trên phần bão cất riêng.

**Điểm mạnh:** nhãn rẻ, mô hình nhỏ và nhanh (gói 49 MB, khoảng 1 giây mỗi ảnh trên CPU Colab), sai số vị trí nhỏ khi mắt rõ. **Điểm yếu:** mỗi ảnh chỉ lấy một đỉnh (hai bão trong khung thì chỉ báo một), mắt mờ hoặc bị mây che thì điểm thấp, không biết kích thước mắt.

### 3.5 Những lần sửa quan trọng (nên giữ để người sau khỏi lặp lại)

1. **Nhãn bị sót mắt.** Ban đầu 71 ảnh bị gán "không thấy mắt", xem lại với ảnh tăng tương phản thì 44 ảnh thật ra có mắt. Chỉ sửa nhãn (chưa train gì) đã nâng AUC của v1 trên nhóm này từ 0,75 lên 0,89.
2. **Ảnh cắt căn giữa theo best-track** làm mô hình có thể "đoán tâm ảnh". Đã chuyển sang cắt ngẫu nhiên.
3. **Bộ ảnh VinSpace có hai loại tỉ lệ khác nhau** (ảnh Sentinel-2 dạng dải hẹp và ảnh khung rộng). Lần chấm đầu dùng chung một tỉ lệ nên điểm thấp hơn thực lực. Đang sửa.

---

## 4. Kết quả (đọc kèm phần giới hạn)

Tất cả trên **tập val** hoặc ảnh mô phỏng. **Tập test chưa được mở.** Ngưỡng và epoch đều chọn trên val nên số liệu **lạc quan hơn thực tế**.

| Phép thử | Kết quả | Mức tin cậy |
|---|---|---|
| Ảnh val nguyên vẹn, có mắt (26 ảnh) | Báo đúng 25/26, sai số vị trí trung vị 4,5 km, lớn nhất 19,7 km | Mẫu nhỏ, chọn ngưỡng trên chính val |
| Ảnh val, bão không thấy mắt (9 ảnh) | Báo SUCCESS 3/9 | Rất ít mẫu |
| Ảnh val, không có bão (20 ảnh) | Báo giả 1/20 | Rất ít mẫu |
| Bão **Dorian 2019** (Đại Tây Dương, AI chưa từng học), SAT-6 mô phỏng, vệ tinh nghiêng và xoay | Tâm mắt cách IBTrACS 10,4 km | **Một** ca, ảnh NASA vẽ lại, giờ chụp là ước lượng |
| Hình học pixel → lat/lon, 6 ảnh mô phỏng | Lệch trung vị 4,4 km | Chỉ chứng minh phép tính nhất quán, vì ảnh được vẽ bằng chính quy ước góc mình giả định |
| Ảnh mẫu VinSpace (347 ảnh) | Rơi trong khung nhãn 60% | **Số tạm, sai tỉ lệ cho một phần ảnh, đang tính lại** |

### Tài nguyên (đo trên CPU của Google Colab, **không phải Jetson**)

| | Đo được | Giới hạn VinSpace |
|---|---|---|
| RAM cao nhất | 362 MB | dưới 4 GB |
| Thời gian | khoảng 1,0 giây/ảnh | dưới 15 phút tổng |
| Dung lượng gói | 49 MB | dưới 5 GB |
| Công suất | **chưa đo** | tối đa 15 W |

---

## 5. Giới hạn đã biết

- **Chưa thử với ảnh SAT-6 thật.** Màu, gamma, cân bằng trắng, vignetting và méo ống kính của camera thật có thể làm kết quả khác.
- **Lat/lon là tạm tính.** Quy ước góc roll / pitch / yaw và hiệu chuẩn ống kính là **giả định**. Sai quy ước thì toạ độ sai dù tìm đúng mắt. Độ nhạy đo được: roll hoặc pitch sai 1° → lệch khoảng 10,5 km; yaw sai 1° → 2,6 km; thời điểm chụp sai 1 giây → 6,9 km.
- Mô hình học chủ yếu từ **bão mạnh (≥ 90 kt)**. Với bão yếu, mắt mờ thì chưa đáng tin.
- Chỉ có **44–82 cơn bão có mắt** trong tập train chính, nên ít đa dạng.
- Nhãn có sai số riêng: hai lần bấm cùng một mắt của chính người gán lệch trung vị 4,1 km.
- Điểm "Confidence" là **điểm của mô hình, chưa phải xác suất thật**.
- SAT-7 chưa hỗ trợ. Giao thức socket và định dạng báo kết quả cho VinSpace chưa làm.
- "Theo dõi bão" mới ở mức nối các lần phát hiện riêng lẻ (ở bước thử Ô 33), chưa nằm trong gói chạy trên vệ tinh.

### Chạy "tự động" nghĩa là gì và chưa nghĩa là gì

- **Đã kiểm chứng (Colab, CPU):** tải gói về, cài thư viện, chạy `main.py` trên một thư mục ảnh. Chương trình tự đọc ảnh, tìm mắt, in kết quả và ghi `results.json`, không cần bấm gì giữa chừng. Đã thử với 9 ảnh gồm cả ảnh hỏng và ảnh không có bão (Ô 30).
- **Khớp quy trình VinSpace:** mặt đất bỏ ảnh vào thư mục input rồi ra lệnh `CONTAINER_START`; container chạy một lần, xử lý cả lô rồi thoát. Gói được viết theo kiểu "chạy một lần rồi thoát".
- **Chưa làm:** tự quét ảnh mới liên tục (VinSpace không yêu cầu), chạy trên Jetson, báo kết quả qua socket, Dockerfile (chưa biết VinSpace cần định dạng container nào), thử với ảnh SAT-6 thật.
- **Về toạ độ:** nếu chỉ cần vị trí tâm mắt trong ảnh (pixel) thì phần này đã có.
---

## 6. Chạy thử

### 6.1 Trên máy tính (kiểm tra trước khi đưa lên vệ tinh)

```bash
unzip storm_detect.zip
cd storm_detect
pip install -r requirements.txt        # nội dung requirements
python main.py <thư_mục_ảnh>           # cú pháp thật: mở main.py hoặc chạy "python main.py --help"
```

Mỗi ảnh có thể đi kèm một file `.json` cùng tên để ra lat/lon. Ví dụ `sat6.jpg` đi với `sat6.json`:

```json
{
  "sat_lat": 27.34, "sat_lon": -78.63, "sat_alt_km": 600,
  "roll": -3.56, "pitch": 4.49, "yaw": 112.3,
  "timestamp": "2019-09-01 18:41 UTC"
}
```

Thiếu một mục thì chương trình in `KHÔNG XÁC ĐỊNH` và nêu thiếu gì. Quy ước dấu và trục của `roll`, `pitch`, `yaw` hiện là **giả định**, cần VinSpace xác nhận.

### 6.2 Mã thoát

- `0`: xử lý xong tất cả ảnh.
- `1`: có ít nhất một ảnh lỗi (file hỏng, sai kích thước...). Các ảnh khác vẫn được xử lý.

Mã lỗi ảnh: `E_READ` (không đọc được), `E_SIZE` (sai kích thước), `E_FOV` (khung quá hẹp, ví dụ SAT-7), `E_SCALE` (thiếu tỉ lệ), `E_BITDEPTH` (uint16 có giá trị lớn hơn 4095, không đoán).

### 6.3 Trên Jetson / đưa vào vệ tinh

**Chưa làm và chưa kiểm chứng.** Khi VinSpace cho môi trường thử, cần đo lại:

1. RAM và thời gian với ảnh 5328 × 4608 thật, chạy trong container giới hạn 4 CPU / 4 GB.
2. **Công suất** (giới hạn 15 W, vượt quá 5 giây là bị cắt nguồn). Chưa đo gì về công suất.
3. Có dùng được GPU / TensorRT trong container không. Hiện gói chạy bằng ONNX trên CPU. Nếu cần TensorRT thì phải build engine **ngay trên board đúng phiên bản JetPack sẽ bay**.
4. Dung lượng đĩa (giới hạn 5 GB). Gói hiện nặng 49 MB.
5. Giao thức socket, mã kết quả và giới hạn dung lượng output do VinSpace quy định. Hiện chương trình mới ghi `results.json` và in ra màn hình.

Gợi ý lệnh giới hạn tài nguyên khi thử trên máy Linux có Docker (cần chỉnh theo môi trường thật):

```bash
docker run --cpus 4 --memory 4g -v $PWD/anh:/data storm-eye python main.py /data
```


---

## 7. Nguồn dữ liệu và ghi công

- NASA GIBS / Worldview (VIIRS true colour): dữ liệu mở của NASA.
- IBTrACS (NOAA NCEI): vị trí và cường độ bão.
- JMA / JAXA Himawari-8/9 qua kho dữ liệu mở của NOAA trên AWS.
- Ảnh mẫu và nhãn do VinSpace cung cấp: **chỉ dùng nội bộ**


