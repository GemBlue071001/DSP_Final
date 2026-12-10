# Hợp đồng sử dụng dự kiến

Đây là giao diện **sẽ triển khai**, chưa phải lệnh đang chạy được.

## Dòng lệnh tách âm thanh

```text
python run.py separate --input <audio> --model <unet|bsroformer> --checkpoint <path> --output-dir <folder> [--model-config <yaml>] [--reduce-crowd] [--crowd-sample <audio>]
```

- Đầu vào WAV/FLAC, hoặc MP3 khi có bộ giải mã; mono/stereo.
- Dùng Spleeter 2-stems cho `unet` và checkpoint BS-RoFormer tương ứng; model
  sau cần YAML đúng checkpoint. Xác minh backend và cấu hình trước khi tích hợp.
- Lưu `vocals_raw.wav` và `instrumental_raw.wav`. Khi bật giảm crowd, lưu thêm
  `vocals_clean.wav` và `instrumental_clean.wav`; giữ các tệp thô.
- `--crowd-sample` là tùy chọn và chỉ có ý nghĩa khi bật giảm crowd. Nếu không
  có, ước lượng thông tin nhiễu từ đầu ra; không dùng tham chiếu ẩn.
- Thiếu tệp, checkpoint/YAML không khớp hoặc định dạng không đọc được: báo lỗi
  có ý nghĩa và kết thúc với mã khác 0, không báo thành công giả.

## Notebook Colab

Notebook gọi cùng các hàm Python và quy tắc tách như dòng lệnh; các ô lần lượt
chuẩn bị dữ liệu, kiểm tra tái tạo, nạp checkpoint và chạy thí nghiệm. Đường dẫn dữ
liệu, checkpoint và đầu ra được người chạy cấu hình; kết quả quan trọng lưu Drive.
