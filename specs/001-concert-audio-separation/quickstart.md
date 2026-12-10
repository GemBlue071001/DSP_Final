# Quickstart: Kế hoạch chạy tối thiểu

**Trạng thái:** Đây là hướng dẫn dự kiến. Mã nguồn, notebook, dữ liệu và checkpoint
chưa được tạo hoặc tải; không chạy các lệnh minh họa cho tới khi implement xong.

## 1. Chuẩn bị

1. Chuẩn bị Colab cho suy luận và thí nghiệm; ghi Python, GPU/CPU và phiên bản thư viện.
2. Tải `MUSDB18-7-WAV.zip` (khoảng 932,8 MB) từ [bản mẫu 7 giây](https://zenodo.org/records/3270814), giải nén và chọn vài bài có stem; chọn thêm tệp crowd hợp lệ.
   Bố trí các tập theo bài/nguồn, giữ test riêng. Kiểm tra giấy phép từng tệp.
   Bản mẫu không phải toàn bộ MUSDB18-HQ; ghi rõ nguồn khi báo cáo.
3. Chuẩn bị Spleeter 2-stems pretrained và checkpoint viperx/YAML từ [spec.md](spec.md);
   xác minh quyền, cấu hình và tương thích. Lưu dữ liệu, checkpoint ngoài mã nguồn.
4. Sau khi có `requirements.txt`, cài bằng `python -m pip install -r requirements.txt`;
   đọc hướng dẫn backend/FFmpeg trong README khi cần.

## 2. Kiểm tra phép tái tạo trước khi tách

Trong notebook, chạy ô kiểm tra STFT → mask bằng 1 → iSTFT với một đoạn mẫu.
Ghi cấu hình, NOLA và cách xử lý biên, số mẫu trước/sau, sai số RMS và lớn nhất.
Không tự điền số liệu trước khi chạy. Sửa bước DSP nếu tái tạo bất thường.

## 3. Suy luận

Nạp hai checkpoint pretrained và chạy cả hai model trên cùng đoạn, không train.
Spleeter dùng cấu hình gốc 44,1 kHz và 4.096/1.024; không thay bằng 2.048/512.
Với dòng lệnh, xem giao diện dự kiến tại
[contracts/cli.md](contracts/cli.md); chọn đường dẫn thật và checkpoint phù hợp.
Notebook và dòng lệnh cùng dùng quy tắc xử lý; BS-RoFormer cần YAML riêng.

## 4. Đánh giá và báo cáo

Tạo đoạn mô phỏng có stem tham chiếu và bốn điều kiện crowd; lưu cả bản thô lẫn
sau giảm crowd. Báo cáo SI-SDR theo từng nguồn, Δ sau − trước và thời gian trên
cùng thiết bị. Thử nghe một vài đoạn concert thật, ghi lỗi và không tính SI-SDR
khi không có tham chiếu. Nộp ít nhất kết quả một đoạn, sai số tái tạo, ma trận
đã chạy/chưa chạy, tên checkpoint và cặp tệp trước/sau. Không mặc định +1 dB đã đạt.
