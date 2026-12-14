# Concert audio separation

Tách bản ghi concert thành ba nguồn: **giọng hát**, **nhạc nền** và **tiếng khán giả**,
bằng cascade: bỏ tiếng khán giả trước, rồi tách giọng từ phần còn lại.
Luồng xử lý nằm trong [FLOW.md](FLOW.md).

Nhánh `main` chỉ giữ luồng cascade. Hai luồng cũ (Spleeter 2-stems, và BS-RoFormer tách
giọng trực tiếp kèm spectral gate) cùng notebook `concert_colab.ipynb` nằm ở nhánh
[`legacy/direct-pipelines`](https://github.com/GemBlue071001/DSP_Final/tree/legacy/direct-pipelines).

## Cascade hoạt động thế nào

```text
crowd        = model crowd (Mel-Band RoFormer của aufr33/viperx) tách từ bản trộn
phần còn lại = bản trộn − crowd
giọng hát    = BS-RoFormer tách từ phần còn lại
nhạc nền     = phần còn lại − giọng hát
```

Ba nguồn cộng lại bằng bản trộn. Nhạc nền không do model nào xuất ra, nó là phần dư sau
các phép trừ. BS-RoFormer chưa gặp tiếng khán giả khi huấn luyện nên dễ nhận nhầm tiếng
hò hét là giọng hát; bỏ crowd trước giúp tránh lỗi này.

Giới hạn: model crowd có thể lấy nhầm một phần giọng hát vào `crowd_raw.wav`, nhất là khi
khán giả là tiếng vỗ tay. Chưa xác minh giấy phép của hai checkpoint; không đăng lại khi
chưa rõ quyền.

## Chạy từ máy local bằng GPU Colab (không cần notebook)

Source nằm trên máy, chỉ runtime GPU là của Colab. Dùng
[Colab CLI](https://github.com/googlecolab/google-colab-cli) qua `colab_run.ps1`.

Cài một lần, sau đó đăng nhập Google khi CLI yêu cầu (chạy `colab new -s sep --gpu T4`
và dán mã xác thực):

```powershell
uv tool install google-colab-cli
```

Chạy trong PowerShell, từ thư mục gốc project (hỗ trợ WAV, FLAC và MP3):

```powershell
.\colab_run.ps1 -InputFile bai_hat.mp3 -OutputDir results\bai_hat
```

Script tạo session GPU, upload `audio.py`, `model.py`, `run.py`, `requirements.txt` và file
đầu vào, cài thư viện, tải checkpoint lên runtime, chạy `run.py`, tải kết quả về
`-OutputDir`, rồi tắt session để không tốn compute units (kể cả khi có lỗi).

| Tham số | Ý nghĩa |
| --- | --- |
| `-InputFile` | File âm thanh local cần tách (bắt buộc) |
| `-OutputDir` | Thư mục local nhận kết quả, phải chưa tồn tại (bắt buộc) |
| `-Gpu` | Loại GPU, mặc định `T4`; `L4`, `A100`... tùy gói |
| `-Session` | Tên session Colab, mặc định `sep` |
| `-KeepSession` | Không tắt session khi xong, để chạy lại nhanh hơn |

Đầu ra trong `-OutputDir`:

| File | Nội dung |
| --- | --- |
| `vocals_raw.wav` | giọng hát |
| `instrumental_raw.wav` | nhạc nền |
| `crowd_raw.wav` | tiếng khán giả |
| `run_metadata.json` | thiết bị, độ dài, thời gian nạp model và tách, đường dẫn checkpoint |

Lưu ý:

- Mỗi runtime mới phải cài lại thư viện và tải lại checkpoint (khoảng 639 MB cho
  BS-RoFormer, cộng thêm model crowd), nên lần đầu mất vài phút. Dùng `-KeepSession` để
  các lần sau bỏ qua bước tải, và chạy `colab stop -s sep` khi xong.
- Checkpoint được tải vào file `.part` rồi mới đổi tên, và bước tải tự thử lại tối đa 2 lần
  khi Colab trả lỗi 503 hoặc mất kết nối.
- Chỉ upload các file Python, `requirements.txt` và đúng một file âm thanh đầu vào,
  không đồng bộ cả thư mục project.
- File `colab_run.ps1` lưu UTF-8 có BOM; giữ nguyên bảng mã này, nếu không Windows
  PowerShell 5.1 đọc sai tiếng Việt.
- Nếu tự gọi `colab` từ Git Bash, đặt `MSYS_NO_PATHCONV=1` và `PYTHONUTF8=1` để tránh
  lỗi đổi đường dẫn `/content/...` và lỗi mã hóa tiếng Việt. Script đã tự đặt hai biến này.

## Chạy trực tiếp `run.py`

Dùng khi đã có môi trường có GPU (Colab, máy cá nhân). Cài thư viện bằng
`pip install -r requirements.txt`, tải bốn file vào `checkpoints/`:

```bash
mkdir -p checkpoints
wget -nc -P checkpoints https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/model_bs_roformer_ep_317_sdr_12.9755.ckpt
wget -nc -P checkpoints https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/main/configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml
wget -nc -P checkpoints https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v.1.0.4/mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt
wget -nc -P checkpoints https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v.1.0.4/model_mel_band_roformer_crowd.yaml
```

Rồi chạy, chọn thư mục kết quả mới cho mỗi lần để tránh ghi đè:

```bash
python run.py separate --input "mixture.wav" \
  --checkpoint "checkpoints/model_bs_roformer_ep_317_sdr_12.9755.ckpt" \
  --model-config "checkpoints/model_bs_roformer_ep_317_sdr_12.9755.yaml" \
  --crowd-checkpoint "checkpoints/mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt" \
  --crowd-config "checkpoints/model_mel_band_roformer_crowd.yaml" \
  --output-dir "results/lan_1"
```

## Dữ liệu và kiểm tra

Dữ liệu và checkpoint không nằm trong repository; `data/`, `results/` và `checkpoints/`
được bỏ qua khi đưa mã lên GitHub. `audio.py` còn các hàm dùng để mô phỏng và đo
(`prepare_music`, `mix_crowd`, `stft`, `istft`, `si_sdr`), dùng với:

- Nhạc và nguồn tham chiếu: [MUSDB18 bản mẫu 7 giây](https://zenodo.org/records/3270814)
  (`MUSDB18-7-WAV.zip`, giải nén vào `data/MUSDB18-7-WAV/`). Đây không phải bản MUSDB18-HQ đầy đủ.
- Tiếng khán giả: [Applause – KentVideoProduction](https://freesound.org/people/KentVideoProduction/sounds/199277/)
  và [Crowd Cheering – SoundsExciting](https://freesound.org/people/SoundsExciting/sounds/365132/)
  trên Freesound, lưu vào `data/crowd/`.
- Concert thật: tự chọn bản ghi có quyền sử dụng phù hợp; [Live Music Archive](https://archive.org/details/etree)
  là một nguồn tham khảo.

Kiểm tra điều kiện sử dụng của từng nguồn. `test.py`, `test_stft.py` (kiểm tra tái tạo STFT–iSTFT)
và các bước mô phỏng dữ liệu, đo SI-SDR và tạo báo cáo trước đây nằm trong notebook của
nhánh `legacy/direct-pipelines`; nhánh `main` chưa có lệnh chạy riêng cho các bước này.
