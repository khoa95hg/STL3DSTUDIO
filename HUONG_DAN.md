# STL 3D STUDIO

Ứng dụng Windows tốc độ cao để duyệt hàng nghìn file STL, dựng thumbnail 3D bằng GPU kèm bộ nhớ đệm thông minh và xem mô hình 3D sắc nét chuẩn Studio.

## Chạy lần đầu
1. Cài Python 3.11+ từ https://www.python.org/downloads/windows/ (bật tùy chọn **Add Python to PATH**).
2. Nhấp đúp `CHAY_PHAN_MEM.bat`. Lần đầu sẽ tự cài thư viện cần thiết (`PySide6`, `numpy`, `numpy-stl`).
3. Dán đường dẫn thư mục chứa file STL (ví dụ `D:\3D Models\Voron`) rồi nhấn **Enter** hoặc **Tải thư viện**.

## Tạo file EXE
Nhấp đúp `DONG_GOI_EXE.bat`. Sau khi hoàn tất, file chạy nằm ở:
`dist\STL 3D STUDIO\STL 3D STUDIO.exe`

## Tính năng nổi bật (Bản 2.0 Studio)
- **Tải thư viện lớn siêu mượt**: Quét thư mục đa luồng không khóa giao diện, lưới hiển thị ảo hóa 60 FPS, ưu tiên dựng ảnh các thẻ đang hiển thị trên màn hình trước và tự lưu bộ nhớ đệm (disk cache) cho những lần mở sau cực nhanh.
- **Hiển thị 3D Studio sắc nét (OpenGL 3.3 + 8x MSAA)**:
  - Hệ thống ánh sáng Studio 3 điểm kết hợp khử răng cưa phần cứng 8x MSAA và hỗ trợ màn hình HiDPI.
  - Đổ bóng **Mượt (Auto-Smooth 38°)** giúp bề mặt cong mịn màng nhưng vẫn giữ nguyên các đường vát/cạnh sắc CAD, hoặc chuyển tức thì sang chế độ **Phẳng (Facets)** và **Lưới cạnh (Wireframe)** để kiểm tra lưới tam giác.
  - Sàn lưới milimet tự động căn tỷ lệ kèm bóng đổ tiếp xúc, 6 bảng màu vật liệu, chế độ **Tự xoay** và các góc nhìn nhanh (`Iso`, `Trước`, `Phải`, `Trên`).
- **Tiện ích nhanh**: Tìm kiếm tức thì theo tên file/thư mục con, sắp xếp đa tiêu chí, thanh trượt phóng to/thu nhỏ thẻ, mở nhanh vị trí file trong Explorer và **Chụp ảnh PNG 2K (1920×1440)**.

## Điều khiển chuột trong khung 3D
- **Kéo chuột trái**: Xoay mô hình 360°
- **Kéo chuột phải / chuột giữa (hoặc Shift + chuột trái)**: Di chuyển mặt phẳng nhìn (Pan)
- **Cuộn con lăn**: Phóng to / thu nhỏ mượt
- **Nhấp đúp chuột trái**: Đặt lại góc nhìn chuẩn
