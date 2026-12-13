# Concert audio separation

Tách giọng hát và nhạc nền bằng Spleeter 2-stems hoặc BS-RoFormer đã huấn luyện.
Luồng xử lý nằm trong [FLOW.md](FLOW.md). Có thể thử giảm tiếng khán giả bằng
spectral gate và so sánh trước/sau với nguồn tham chiếu.

## Dữ liệu

Dữ liệu và checkpoint không nằm trong repository. Tải riêng và đặt trong
`My Drive/DSP-Final` khi chạy Colab:

- Nhạc và các nguồn tham chiếu: [MUSDB18 bản mẫu 7 giây](https://zenodo.org/records/3270814), tải `MUSDB18-7-WAV.zip` và giải nén vào `data/MUSDB18-7-WAV/`. Đây không phải bản MUSDB18-HQ đầy đủ.
- Tiếng khán giả đang dùng: [Applause – KentVideoProduction](https://freesound.org/people/KentVideoProduction/sounds/199277/) và [Crowd Cheering – SoundsExciting](https://freesound.org/people/SoundsExciting/sounds/365132/) trên Freesound. Lưu hai file WAV vào `data/crowd/` và giữ tên như mục 8 của notebook.
- Concert thật: tự chọn bản ghi có quyền sử dụng phù hợp; [Live Music Archive](https://archive.org/details/etree) là một nguồn tham khảo. Ghi nguồn của từng đoạn đã chọn.

Kiểm tra điều kiện sử dụng của từng nguồn. Thư mục `results/` dùng lưu kết quả;
`checkpoints/` dùng lưu trọng số model. Cả hai đều được bỏ qua khi đưa mã lên GitHub.

## Chuẩn bị trên Colab

1. Chọn T4 GPU, kết nối runtime và Google Drive như trong notebook.
2. Tải `audio.py`, `model.py`, `run.py` và `requirements.txt` mới nhất từ project
   lên `My Drive/DSP-Final`. Chạy ô sau để cài thư viện:

```python
%cd /content/drive/MyDrive/DSP-Final
!pip install -r requirements.txt
```

3. Tải checkpoint và YAML gốc của BS-RoFormer vào Drive:

```python
!mkdir -p checkpoints
!wget -nc -P checkpoints https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/model_bs_roformer_ep_317_sdr_12.9755.ckpt
!wget -nc -P checkpoints https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/main/configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml
```

Checkpoint khoảng 639 MB; cần kết nối mạng và đủ chỗ trên Drive. Nếu tải lỗi,
xóa file tải dở trước khi chạy lại. MSST `0.1.0` được cài từ `requirements.txt`.
Checkpoint do viperx cung cấp qua [kho model](https://github.com/TRvlvr/model_repo);
[YAML gốc](https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/main/configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml)
giữ thông số model, gồm STFT 2048/441 và 44,1 kHz. Chưa xác minh được giấy phép
phân phối riêng của trọng số; không đăng lại checkpoint khi chưa rõ quyền.
Đã tải thành công checkpoint và YAML; BS-RoFormer tạo được hai đầu ra trên CPU.
Người dùng cũng đã chạy lệnh tách trên Colab với GPU; bước gate mới cần chạy lại.

## Tách bằng BS-RoFormer

Thay đường dẫn sau `--input` bằng file âm thanh của bạn. Chọn thư mục kết quả mới
cho mỗi lần chạy để tránh ghi đè:

```python
!python run.py separate --input "results/simulated/DUONG_DAN_CUA_BAN/mixture.wav" --model bsroformer --checkpoint "checkpoints/model_bs_roformer_ep_317_sdr_12.9755.ckpt" --model-config "checkpoints/model_bs_roformer_ep_317_sdr_12.9755.yaml" --output-dir "results/bsroformer/lan_1"
```

Mở `results/bsroformer/lan_1` trên Drive để nghe `vocals_raw.wav` và
`instrumental_raw.wav`. Nhạc nền được tính bằng bản trộn trừ giọng hát; nó có thể
vẫn chứa tiếng khán giả và phần giọng tách chưa hết.

## Cascade: bỏ tiếng khán giả trước, rồi tách giọng

Cách `direct` ở trên đưa thẳng bản trộn vào BS-RoFormer. Model này chưa gặp tiếng khán giả
khi huấn luyện, nên toàn bộ crowd bị đẩy vào nhạc nền và tiếng hò hét có thể bị nhận nhầm là
giọng hát. Cách `cascade` tách thành ba nguồn nối tiếp:

```text
crowd        = model crowd (Mel-Band RoFormer của aufr33/viperx) tách từ bản trộn
phần còn lại = bản trộn − crowd
giọng hát    = BS-RoFormer tách từ phần còn lại
nhạc nền     = phần còn lại − giọng hát
```

Ba nguồn cộng lại bằng bản trộn. Cần thêm checkpoint và YAML của model crowd:

```python
!wget -nc -P checkpoints https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v.1.0.4/mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt
!wget -nc -P checkpoints https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v.1.0.4/model_mel_band_roformer_crowd.yaml
!python run.py separate --pipeline cascade --input "mixture.wav" --model bsroformer --checkpoint "checkpoints/model_bs_roformer_ep_317_sdr_12.9755.ckpt" --model-config "checkpoints/model_bs_roformer_ep_317_sdr_12.9755.yaml" --crowd-checkpoint "checkpoints/mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt" --crowd-config "checkpoints/model_mel_band_roformer_crowd.yaml" --output-dir "results/cascade/lan_1"
```

Đầu ra: `vocals_raw.wav`, `instrumental_raw.wav`, `crowd_raw.wav`, `run_metadata.json`.
`cascade` chỉ dùng với `--model bsroformer` và không dùng cùng `--reduce-crowd`.
Chưa xác minh giấy phép của checkpoint crowd; không đăng lại khi chưa rõ quyền.

Giới hạn: model crowd có thể lấy nhầm một phần giọng hát vào `crowd_raw.wav`, và trên một
số đoạn có vỗ tay thì `direct` cho giọng tốt hơn. Số liệu so sánh nằm trong
[BAO_CAO_NHAP.md](BAO_CAO_NHAP.md).

## Chạy từ máy local bằng GPU Colab (không cần notebook)

Source nằm trên máy, chỉ runtime GPU là của Colab. Dùng
[Colab CLI](https://github.com/googlecolab/google-colab-cli) qua `colab_run.ps1`.
Script hỗ trợ BS-RoFormer với hai cách: `cascade` (mặc định) và `direct`.

Cài một lần, sau đó đăng nhập Google khi CLI yêu cầu (chạy `colab new -s sep --gpu T4`
và dán mã xác thực):

```powershell
uv tool install google-colab-cli
```

Chạy trong PowerShell, từ thư mục gốc project:

```powershell
.\colab_run.ps1 -InputFile bai_hat.mp3 -OutputDir results\bai_hat
.\colab_run.ps1 -InputFile bai_hat.mp3 -OutputDir results\bai_hat_direct -Pipeline direct -ReduceCrowd
```

Script tạo session GPU, upload `audio.py`, `model.py`, `run.py`, `requirements.txt` và file
đầu vào, cài thư viện, tải checkpoint lên runtime, chạy `run.py`, tải kết quả về
`-OutputDir`, rồi tắt session để không tốn compute units (kể cả khi có lỗi).

| Tham số | Ý nghĩa |
| --- | --- |
| `-InputFile` | File âm thanh local cần tách: WAV, FLAC hoặc MP3 (bắt buộc) |
| `-OutputDir` | Thư mục local nhận kết quả, phải chưa tồn tại (bắt buộc) |
| `-Pipeline` | `cascade` (mặc định) hoặc `direct` |
| `-ReduceCrowd` | Áp spectral gate sau khi tách; chỉ dùng với `direct` |
| `-CrowdSample` | File chỉ chứa tiếng khán giả; chỉ dùng cùng `-ReduceCrowd` |
| `-Gpu` | Loại GPU, mặc định `T4`; `L4`, `A100`... tùy gói |
| `-Session` | Tên session Colab, mặc định `sep` |
| `-KeepSession` | Không tắt session khi xong, để chạy lại nhanh hơn |

Lưu ý:

- Mỗi runtime mới phải cài lại thư viện và tải lại checkpoint (khoảng 639 MB cho
  BS-RoFormer, thêm model crowd khi dùng `cascade`), nên lần đầu mất vài phút. Dùng
  `-KeepSession` để các lần sau bỏ qua bước tải, và chạy `colab stop -s sep` khi xong.
- Checkpoint được tải vào file `.part` rồi mới đổi tên, và bước tải tự thử lại tối đa 2 lần
  khi Colab trả lỗi 503 hoặc mất kết nối.
- Chỉ upload các file Python, `requirements.txt` và đúng một file âm thanh đầu vào,
  không đồng bộ cả thư mục project hay `data/`.
- File `colab_run.ps1` lưu UTF-8 có BOM; giữ nguyên bảng mã này, nếu không Windows
  PowerShell 5.1 đọc sai tiếng Việt.
- Nếu tự gọi `colab` từ Git Bash, đặt `MSYS_NO_PATHCONV=1` và `PYTHONUTF8=1` để tránh
  lỗi đổi đường dẫn `/content/...` và lỗi mã hóa tiếng Việt. Script đã tự đặt hai biến này.
- Đã chạy thử trên T4 với đoạn 7,08 giây và một bài hát 2 phút 45 giây. Chưa thử
  `-CrowdSample`.

## Tách bằng Spleeter

Chạy ô chuẩn bị Spleeter trong notebook để có backend `/content/spleeter_backend_459c765`
và checkpoint chuyển đổi, sau đó:

```python
!python run.py separate --input "results/simulated/DUONG_DAN_CUA_BAN/mixture.wav" --model unet --checkpoint "checkpoints/spleeter_2stems_v1_4_0.pt" --backend-dir "/content/spleeter_backend_459c765" --output-dir "results/spleeter/lan_1"
```

Khi runtime ngắt kết nối, các file trong `/content` cần chuẩn bị lại.

## Giảm crowd và so sánh

Thêm `--reduce-crowd` vào lệnh tách để lưu thêm `vocals_clean.wav` và
`instrumental_clean.wav`. Thêm `--crowd-sample "đường/dẫn/mẫu.wav"` nếu có một
file chỉ chứa crowd; nếu không, gate tự ước lượng từ từng nguồn đã tách.
Thông tin cách ước lượng và tham số nằm trong `crowd_reduction.json`.
Mỗi lần tách cũng lưu `run_metadata.json`: model, checkpoint, độ dài, thiết bị,
thời gian nạp model, tách và giảm crowd. Không so sánh thời gian khác thiết bị.

Trong notebook, mục 11 chạy hai model; mục 12 so sánh bản thô và sau gate với
tham chiếu; mục 13 kiểm tra điều kiện không crowd. Mục 14–16 tạo ma trận, hỗ trợ
nghe concert thật và xuất báo cáo từ kết quả đã chạy. SI-SDR càng cao thường càng
gần tham chiếu; Δ là điểm sau trừ điểm trước. Gate có thể làm mất nhạc hoặc làm
điểm giảm. Đã so sánh mức 0,3 và 0,6 trên một đoạn validation có/không crowd;
chọn sơ bộ strength 0,3 và floor 0,5 để giảm mất nhạc, giữ cố định khi thử test.
Một đoạn chưa đủ đánh giá độ ổn định; không mặc định đạt +1 dB.

Kiểm tra trên CPU với BS-RoFormer và mẫu validation `T010_example` (SNR 0 dB):
khi cấp 1 giây crowd riêng từ cùng bản ghi nhưng ngoài đoạn đã trộn, ΔSI-SDR
vocals là −0,30 dB và instrumental là +1,14 dB. Trường hợp không crowd, hai giá
trị tương ứng là −1,00 và −2,46 dB. Chưa nghe hoặc kiểm chứng kết quả này trên Colab.
