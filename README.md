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
