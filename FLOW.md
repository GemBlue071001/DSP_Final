# Luồng xử lý

> Hai mô hình cho hai nguồn giọng hát và nhạc nền: U-Net (Spleeter) và BS-RoFormer. Giảm
> tiếng khán giả bằng spectral gate, chấm bằng SI-SDR khi có tham chiếu. Cascade (model
> khán giả rồi mới tách) là phần mở rộng.

## Tách (`run.py separate`)

1. Đọc WAV/FLAC/MP3, giữ mono/stereo, chuyển về 44,1 kHz.
2. `stft`/`istft` trong `audio.py` tự viết bằng NumPy: đệm n_fft/2 mẫu, chia khung, nhân
   cửa sổ Hann tuần hoàn, `rfft`; chiều ngược dùng `irfft`, cộng chồng lấp rồi chia cho
   tổng bình phương cửa sổ. PyTorch chỉ dùng làm kiểu tensor. Mặc định 2.048/512, đệm phản
   chiếu (spectral gate); Spleeter dùng 4.096/1.024, đệm 0. BS-RoFormer và model khán giả
   dùng STFT bên trong MSST, không dùng hai hàm này.
3. U-Net (`--model unet`): lấy biên độ các bin thấp, cắt đoạn 512 khung, hai U-Net ước
   lượng giọng và nhạc nền, tạo mask tỉ lệ bình phương rồi nhân vào phổ phức của bản trộn.
   Nhạc nền là đầu ra trực tiếp của mô hình.
   - `--freq-bins 1024` (mặc định, tới khoảng 11 kHz) hoặc `1536` (tới khoảng 16,5 kHz,
     cùng trọng số). Phần tần số phía trên được đặt 0.
   - Mask giọng + mask nhạc nền = 1, nên tiếng khán giả phải rơi vào một trong hai.
4. BS-RoFormer (`--model bsroformer`): giọng là đầu ra mô hình, nhạc nền = bản trộn − giọng,
   nên tiếng khán giả thường ở lại trong nhạc nền.
5. `--reduce-crowd`: spectral gate ước lượng nhiễu từ mẫu khán giả hoặc từ chính đầu ra,
   làm mượt mask. Gate có thể làm mất nhạc.
6. `--pipeline cascade` (mở rộng): `crowd = model crowd(mix)`, rồi tách `mix − crowd` bằng
   BS-RoFormer (nhạc nền = phần còn lại − giọng) hoặc U-Net (nhạc nền là đầu ra mô hình, nên
   ba nguồn không cộng lại đúng bằng bản trộn). Không dùng cùng `--reduce-crowd`. Model
   khán giả có thể lấy nhầm một phần giọng.
7. Lưu WAV số thực và `run_metadata.json` (thiết bị, độ dài, thời gian, cấu hình).
   `colab_run.ps1` chạy BS-RoFormer (`cascade` hoặc `direct`) từ máy local trên GPU Colab;
   chưa chạy được U-Net.

## Thí nghiệm (`evaluate.py`)

1. Lấy một bài MUSDB18 và một bản thu khán giả theo split (validation hoặc test).
2. `prepare_music` áp một tiếng vang 80 ms cho mọi stem, nên tham chiếu có cùng vang với
   bản trộn; `mix_crowd` thêm khán giả ở −5/0/+5 dB hoặc không thêm (seed 17).
3. Mask bằng 1 cho 2.048/512 và 4.096/1.024: NOLA, số mẫu, sai số, độ lệch phổ so với
   `torch.stft` → `stft_check.json`.
4. Giữ biên độ nguồn tham chiếu, tái tạo với pha bản trộn và pha nguồn → `phase.csv`.
5. U-Net 11 kHz, U-Net 16 kHz, BS-RoFormer × điều kiện × trước/sau gate: SI-SDR, Δ so với
   trước gate, thời gian → `matrix.csv`, kèm file WAV để nghe theo cặp.
6. Chọn strength và cấu hình trên validation, rồi chạy test một lần. Mốc +1 dB là mục
   tiêu, không phải kết quả. Concert thật không có tham chiếu: chỉ nghe và ghi lỗi.

## Fine-tune thử (`train.py`)

Nạp trọng số Spleeter, trộn giọng với nhạc nền của MUSDB18 7 giây, học trên biên độ STFT
bằng loss L1 cho cả hai U-Net. BatchNorm giữ thống kê cũ. Với `--crowd-dir`, 3/4 số mẫu
được trộn thêm tiếng khán giả (SNR −5/0/5 dB) và mục tiêu nhạc nền là bản trộn − giọng, để
U-Net đẩy khán giả sang nhạc nền; bản thu khán giả train phải khác bản của validation/test. In loss và
SI-SDR trước/sau, lưu checkpoint mới. Đây là phép chạy thử để hiểu quy trình, không đủ để
kết luận mô hình tốt hơn. Bài validation và test của `evaluate.py` không được dùng.

## Chạy trên Colab

Mã backend pt-spleeter không nằm trong repository, mỗi phiên tải lại:

```bash
for f in unet.py splitter.py tf2pytorch.py; do
  wget -q -P backend https://raw.githubusercontent.com/dcyoung/pt-spleeter/459c765e8f3d52640d1b5bc5d96ebdbe94ab0762/$f
done
pip install -r requirements.txt
python evaluate.py --backend-dir backend --output results/validation_1
python train.py --checkpoint checkpoints/spleeter_2stems_v1_4_0.pt --backend-dir backend \
  --output checkpoints/spleeter_finetune.pt
```

Cần sẵn `data/MUSDB18-7-WAV/`, `data/crowd/`, `checkpoints/spleeter_2stems_v1_4_0.pt` và
checkpoint cùng YAML của BS-RoFormer.

`colab_train.ps1` chạy các bước trên từ máy local bằng Colab CLI: mount Google Drive (lần đầu
mỗi phiên cần cấp quyền trên trình duyệt rồi nhấn Enter), tải MUSDB18 7 giây về runtime, giữ
checkpoint Spleeter/BS-RoFormer trong `MyDrive/DSP-Final/checkpoints`, chạy `train.py` rồi
`evaluate.py` (U-Net gốc, U-Net fine-tune, BS-RoFormer). Checkpoint mới, log và kết quả chấm
nằm trên Drive; log, JSON và CSV được tải về `results/colab_train_<thời gian>`.
