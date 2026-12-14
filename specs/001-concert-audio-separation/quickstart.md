# Quickstart

Hướng dẫn chạy đầy đủ nằm trong [README.md](../../README.md); luồng xử lý trong [FLOW.md](../../FLOW.md).
Giao diện dòng lệnh: [contracts/cli.md](contracts/cli.md).

## Chạy nhanh

1. Cài Colab CLI một lần (`uv tool install google-colab-cli`) và đăng nhập Google khi được yêu cầu.
2. Từ thư mục gốc project, trong PowerShell:

```powershell
.\colab_run.ps1 -InputFile bai_hat.mp3 -OutputDir results\bai_hat
```

3. Mở `results\bai_hat` để nghe `vocals_raw.wav`, `instrumental_raw.wav`, `crowd_raw.wav`.

## Kiểm tra và đánh giá

- Kiểm tra tái tạo STFT → mask bằng 1 → iSTFT (`test_stft.py` và mục 7 của notebook) nằm ở nhánh `legacy/direct-pipelines`.
- Với dữ liệu có nguồn tham chiếu, dùng `prepare_music` và `mix_crowd` để tạo bản trộn mô phỏng
  (SNR −5/0/+5 dB hoặc không crowd) và `si_sdr` để chấm từng nguồn. Không tự điền số liệu
  trước khi chạy; không mặc định +1 dB đã đạt.
- Concert thật không có tham chiếu: nghe và ghi nhận lỗi, không tính SI-SDR.
- Kiểm tra giấy phép dữ liệu và checkpoint; lưu dữ liệu, checkpoint và kết quả ngoài mã nguồn.
- Notebook, Spleeter và spectral gate: xem nhánh `legacy/direct-pipelines`.
