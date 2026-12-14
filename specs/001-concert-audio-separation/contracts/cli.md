# Hợp đồng sử dụng

Giao diện dòng lệnh đã triển khai trên nhánh `main` (chỉ luồng cascade). Giao diện cũ có
`--model unet|bsroformer`, `--reduce-crowd` và `--crowd-sample` nằm ở nhánh `legacy/direct-pipelines`.

## Dòng lệnh tách âm thanh

```text
python run.py separate --input <audio> --checkpoint <ckpt BS-RoFormer> --model-config <yaml BS-RoFormer>
                       --crowd-checkpoint <ckpt crowd> --crowd-config <yaml crowd> --output-dir <folder>
```

- Đầu vào WAV/FLAC, hoặc MP3 khi có bộ giải mã; mono/stereo; đổi về 44,1 kHz khi đọc.
- Cascade: `crowd = model crowd(mix)`; `phần còn lại = mix − crowd`; `vocals = BS-RoFormer(phần còn lại)`;
  `instrumental = phần còn lại − vocals`. Mỗi model cần YAML đúng checkpoint của nó.
- Lưu `vocals_raw.wav`, `instrumental_raw.wav`, `crowd_raw.wav` và `run_metadata.json`.
- Thư mục đầu ra không được chứa sẵn các file này; nếu có, báo lỗi và không ghi đè.
- Thiếu tệp, checkpoint/YAML không khớp hoặc định dạng không đọc được: báo lỗi
  có ý nghĩa và kết thúc với mã khác 0, không báo thành công giả.

## Chạy từ máy local bằng GPU Colab

```powershell
.\colab_run.ps1 -InputFile <audio> -OutputDir <folder mới> [-Gpu T4] [-Session sep] [-KeepSession]
```

Script dùng Colab CLI: tạo session GPU, upload mã nguồn và file âm thanh, cài thư viện, tải checkpoint,
chạy `run.py`, tải kết quả về `-OutputDir` rồi tắt session (trừ khi có `-KeepSession`).
