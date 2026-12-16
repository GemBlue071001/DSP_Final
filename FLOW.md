# Luồng xử lý dự kiến

> Có thể tách hai nguồn (direct) hoặc ba nguồn giọng/nhạc nền/crowd (cascade), giảm crowd
> bằng spectral gate và tính SI-SDR khi có tham chiếu.

1. Đọc WAV/FLAC/MP3, giữ mono/stereo và chuyển về 44,1 kHz; chuẩn bị dữ liệu
   tham chiếu, chọn model và checkpoint. Có thể ghi kết quả thành WAV số thực.
   `prepare_music` cộng drums + bass + other, tùy chọn áp cùng RIR, rồi dùng
   chung hệ số chống clipping cho bản trộn và hai tham chiếu. `mix_crowd` thêm
   crowd ở −5/0/+5 dB hoặc không thêm; trả thông tin đoạn, split, nguồn và seed.
   Notebook chọn split trước khi trộn, tạo mẫu có vang và lưu mix, hai tham chiếu
   cùng metadata vào thư mục riêng trong `results/simulated`.
2. `stft`/`istft` trong `audio.py` tự viết bằng NumPy: đệm n_fft/2 mẫu, chia khung,
   nhân cửa sổ Hann tuần hoàn, `rfft`; chiều ngược dùng `irfft`, cộng chồng lấp rồi chia
   cho tổng bình phương cửa sổ. PyTorch chỉ dùng làm kiểu tensor. Mặc định 2.048/512, đệm
   phản chiếu (spectral gate dùng cấu hình này); Spleeter dùng 4.096/1.024, đệm 0 theo cấu
   hình gốc. BS-RoFormer và model crowd dùng STFT bên trong MSST, không dùng hai hàm này.
   `test_stft.py` so với `torch.stft`/`istft` cho cả hai cấu hình; notebook kiểm tra mask
   bằng 1, độ dài, NOLA và sai số, lưu kết quả vào `results/stft_check.json`.
3. Chuẩn bị checkpoint, dùng `model.py` và `run.py separate` tách hai nguồn.
   Spleeter xuất accompaniment trực tiếp; BS-RoFormer lấy mix trừ vocals.
   Cả hai đầu ra có thể còn tiếng khán giả; không tự train model.
   Với `--pipeline cascade` (chỉ BS-RoFormer), `CascadeSeparator` tách ba nguồn nối tiếp:
   `crowd = model crowd(mix)`; `phần còn lại = mix − crowd`;
   `vocals = BS-RoFormer(phần còn lại)`; `instrumental = phần còn lại − vocals`.
   Ba nguồn cộng lại bằng mix. Lý do: BS-RoFormer chưa gặp tiếng khán giả khi huấn luyện
   nên đẩy crowd vào nhạc nền và có thể nhận nhầm tiếng hò hét là giọng hát. Model crowd
   có thể lấy nhầm một phần giọng; cascade không dùng cùng `--reduce-crowd`.
   `colab_run.ps1` chạy bước này từ máy local trên GPU Colab (mặc định cascade).
4. Lưu các nguồn thô (thêm `crowd_raw.wav` với cascade). Nếu bật giảm crowd, ước lượng phổ từ mẫu crowd được cung cấp
   hoặc từ chính đầu ra, làm mượt mask và lưu thêm hai nguồn sau xử lý. Gate có
   thể làm mất nhạc; tham số 0,3/0,5 được chọn sơ bộ trên một đoạn validation.
5. Ghi thiết bị, độ dài và thời gian tách/giảm crowd vào `run_metadata.json`.
   Với dữ liệu có tham chiếu, đo SI-SDR trước/sau và Δ cho từng nguồn; kiểm tra
   cả điều kiện không crowd. Notebook tổng hợp ma trận và báo cáo từ kết quả đã
   xác minh; với concert thật, người nghe ghi nhận lỗi, không tính SI-SDR.
