# Luồng xử lý

> Tách bản trộn thành giọng hát, nhạc nền và tiếng khán giả bằng cascade.
> Spleeter, BS-RoFormer tách trực tiếp và spectral gate nằm ở nhánh `legacy/direct-pipelines`.

1. **Đọc âm thanh.** `read_audio` (`audio.py`) đọc WAV/FLAC/MP3 (MP3 qua FFmpeg khi cần),
   giữ mono/stereo và đổi về 44,1 kHz bằng `resample_poly`. Dữ liệu phải hữu hạn, không rỗng.
2. **Nạp hai model** bằng `CascadeSeparator` (`model.py`): model crowd (Mel-Band RoFormer,
   aufr33/viperx) và BS-RoFormer (viperx). Cả hai chạy qua MSST, giữ cấu hình YAML gốc của
   checkpoint; không tự train model.
3. **Tách ba nguồn nối tiếp** (`CascadeSeparator.separate`):
   `crowd = model crowd(mix)`; `phần còn lại = mix − crowd`;
   `vocals = BS-RoFormer(phần còn lại)`; `instrumental = phần còn lại − vocals`.
   Ba nguồn cộng lại bằng mix. Nhạc nền không do model nào xuất ra mà là phần dư sau các
   phép trừ, nên sai sót của hai model đều dồn vào đó. BS-RoFormer chưa gặp tiếng khán giả
   khi huấn luyện nên dễ nhận nhầm tiếng hò hét là giọng hát; bỏ crowd trước giúp tránh lỗi
   này. Model crowd có thể lấy nhầm một phần giọng vào crowd.
4. **Ghi kết quả** (`run.py`): `vocals_raw.wav`, `instrumental_raw.wav`, `crowd_raw.wav` dạng WAV
   số thực, cùng `run_metadata.json` (thiết bị, độ dài, thời gian nạp model và tách, đường dẫn
   checkpoint). Không ghi đè: thư mục đầu ra phải chưa có các file này.
5. **Chạy từ máy local.** `colab_run.ps1` tạo session GPU qua Colab CLI, upload source và file
   âm thanh, cài thư viện, tải checkpoint, chạy `run.py`, tải kết quả về rồi tắt session.

Công cụ đo (không nằm trong luồng chạy): `audio.py` có `prepare_music` và `mix_crowd` để tạo bản
trộn mô phỏng với tham chiếu, `stft`/`istft` tự viết (bước kiểm tra tái tạo nằm ở nhánh legacy) và `si_sdr`
để chấm từng nguồn khi có tham chiếu. Với concert thật không có tham chiếu, chỉ nghe và ghi nhận lỗi.
