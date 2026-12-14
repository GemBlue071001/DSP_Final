# Research: Tách âm thanh concert

> **Cập nhật phạm vi (2026-12-14):** nhánh `main` chỉ giữ luồng cascade (model crowd rồi BS-RoFormer, ba nguồn giọng/nhạc nền/khán giả). Spleeter, BS-RoFormer tách trực tiếp, spectral gate và notebook nằm ở nhánh `legacy/direct-pipelines`. Tài liệu này là kế hoạch ban đầu nên còn mô tả các luồng đó; xem `README.md` và `FLOW.md` ở thư mục gốc cho trạng thái hiện tại.

## Âm thanh và tái tạo

**Decision:** Dùng PyTorch STFT/iSTFT với cửa sổ Hann tuần hoàn, FFT/cửa sổ 2.048,
hop 512, `center=True`, phổ phức và `length` bằng số mẫu gốc. Kiểm tra NOLA bằng
SciPy với `noverlap=1536`, đồng thời kiểm tra biên và phép round-trip thực tế.

**Rationale:** Phổ là cách biểu diễn âm thanh theo thời gian và tần số. Giữ cùng
cửa sổ, padding và độ dài để việc tái tạo không tự tạo sai lệch. Ghi sai số lớn
nhất và RMS; chưa đặt ngưỡng số khi chưa chạy.

**Alternatives:** Librosa hoặc SciPy xử lý toàn bộ; PyTorch thuận tiện dùng chung
với model. Chỉ kiểm tra điều kiện chồng lấp là chưa đủ để xác nhận cả biên.

**Sources:** [torch.stft](https://docs.pytorch.org/docs/stable/generated/torch.stft.html),
[torch.istft](https://docs.pytorch.org/docs/stable/generated/torch.istft.html),
[SciPy check_NOLA](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.check_NOLA.html).

## Hai mô hình

**Decision:** Chọn Spleeter 2-stems pretrained (vocals và accompaniment). Cấu hình
gốc là 44,1 kHz, 4.096/1.024; mỗi nguồn được ước lượng bởi một U-Net. Khảo sát
backend PyTorch pt-spleeter và cách ghép STFT/iSTFT tự viết theo đúng checkpoint;
xác minh quyền, trọng số, khả năng chạy Colab và kết quả tích hợp. So sánh với BS-RoFormer
viperx qua MSST; giữ YAML gốc (hop 441), nhạc nền là mix trừ vocals.

**Rationale:** U-Net giúp giải thích DSP; checkpoint là đối chiếu có sẵn. Khác biệt
điểm còn do dữ liệu và cách tạo đầu ra, không thể quy riêng cho kiến trúc hay pha.

**Alternatives:** Huấn luyện BS-RoFormer từ đầu hoặc thêm Demucs: ngoài phạm vi.

**Sources:** [Spleeter](https://github.com/deezer/spleeter),
[pt-spleeter](https://github.com/dcyoung/pt-spleeter),
[Cấu hình Spleeter 2-stems](https://github.com/deezer/spleeter/blob/master/spleeter/resources/2stems.json),
[Cấu hình checkpoint](https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/main/configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml),
[MSST](https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/main/docs/getting_started.md),
[Colab FAQ](https://research.google.com/colaboratory/faq.html).
### Kiểm tra Spleeter 2-stems — 2026-12-09

- [Cấu hình 2-stems](https://github.com/deezer/spleeter/blob/master/spleeter/resources/2stems.json):
  44.100 Hz stereo, cửa sổ 4.096, hop 1.024, 1.024 bin tần số và 512 khung;
  đầu ra `vocals` và `accompaniment`, không tạo accompaniment bằng phần dư.
  [Backend pt-spleeter](https://github.com/dcyoung/pt-spleeter/blob/master/splitter.py)
  dùng hai U-Net và mask tỉ lệ; khác bước đệm biên `audio.py` hiện tại, cần
  đối chiếu cẩn thận trước khi ghép DSP tự viết.
- [Trọng số gốc v1.4.0](https://github.com/deezer/spleeter/releases/download/v1.4.0/2stems.tar.gz)
  đã tải thử trong thư mục tạm: 73.109.797 byte; SHA-256
  `f3a90b39dd2874269e8b05a48a86745df897b848c61f3958efc80a39152bd692`.
  Kho lưu chứa `model.index`, `model.meta`, `model.data-00000-of-00001`.
  Không lưu checkpoint vào dự án trong bước kiểm tra.
- [Giấy phép mã Spleeter](https://github.com/deezer/spleeter/blob/master/LICENSE)
  và [mã pt-spleeter](https://github.com/dcyoung/pt-spleeter/blob/master/LICENSE)
  là MIT. [Bài báo Spleeter](https://www.theoj.org/joss-papers/joss.02154/10.21105.joss.02154.pdf)
  mô tả cả trọng số theo MIT; README chỉ nêu mã, nên ghi nguồn và bảo lưu việc
  xác minh điều kiện phân phối lại trọng số. Quyền sử dụng âm nhạc xét riêng.
- Chuyển trọng số thực tế bằng TensorFlow CPU 2.20.0 và PyTorch 2.5.1 trên máy
  (Python 3.12.8) trong môi trường tạm: nạp được cả `vocals` và `accompaniment`.
  Tuy nhiên, `Splitter.separate()` gốc lỗi vì `torch.istft` yêu cầu tensor phức;
  backend đang truyền dạng thực có chiều real/imag. Cần điều chỉnh và kiểm tra
  kết quả trước khi dùng, gồm cắt/đệm về đúng độ dài đầu vào.
- Colab quan sát trong phiên có Python 3.13.16, PyTorch 2.14.1+cu130 và GPU T4.
  [Requirements gốc pt-spleeter](https://github.com/dcyoung/pt-spleeter/blob/master/requirements.txt)
  ghim TensorFlow 2.10.0 và PyTorch 1.13.0, khác môi trường trên; không tự ý hạ
  phiên bản. Đã chuyển checkpoint và chạy tách thành công trên phiên Colab này,
  theo kết quả người dùng cung cấp; chưa kết luận chất lượng tách.
- T012: `model.py` nạp checkpoint gốc hoặc checkpoint PyTorch đã chuyển; xử lý
  phổ phức với 4.096/1.024, đệm biên bằng 0, giữ 1.024 bin và mask tỉ lệ của
  backend. Với pt-spleeter commit `459c765e8f3d52640d1b5bc5d96ebdbe94ab0762`,
  TensorFlow CPU 2.20.0 và PyTorch 2.5.1 trên máy, đã chuyển/nạp lại checkpoint
  và tách một đoạn stereo từ mẫu T010. So với phổ backend, sai số lớn nhất sau
  tái tạo là 2,68e-7; đã kiểm tra mono ngắn và đoạn dài hơn 512 khung. Đây là
  kiểm tra trên máy, không phải kiểm chứng trên Colab hay kết quả chất lượng.
- T013: Hai ô notebook tải backend theo commit cố định, kiểm tra SHA-256 trọng số,
  chuyển checkpoint trong tiến trình riêng và lưu hai đầu ra cùng metadata.
  Đã chạy hai ô trên Windows/Python 3.12.8, PyTorch 2.5.1, GPU RTX 3050 với mẫu
  T010: hai đầu ra stereo 312.228 mẫu tại 44,1 kHz, hữu hạn.
- Colab: người dùng báo chạy thành công các ô chuẩn bị và tách; Python 3.13.16,
  PyTorch 2.14.1+cu130, Tesla T4. Mẫu đầu vào stereo 312.228 mẫu ở 44,1 kHz;
  ô tách kiểm tra đầu ra đúng hình dạng và hữu hạn. Kết quả lưu trong Drive tại
  `DSP-Final/results/spleeter/20261209_142221_319495`. Chưa nghe hay đo SI-SDR.

## Dữ liệu

**Decision:** Dùng trước bản mẫu MUSDB18 7 giây (WAV khoảng 932,8 MB) cho nhạc;
MUSDB18-HQ đầy đủ (22,7 GB) là lựa chọn về sau. Bản mẫu không phải toàn bộ HQ;
ghi rõ nguồn, thời lượng và kiểm tra stem thực tế trước đánh giá. Dùng CrowdioSet cho crowd, PaRIRset tùy chọn
cho tiếng vang và bản thu phù hợp từ Live Music Archive để nghe. Tải số ít tệp;
chia theo bài và bản ghi crowd trước khi trộn; tách địa điểm vang nếu đánh giá
khả năng tổng quát hóa. Theo dõi train/validation/test và các nguồn được cấp phép.

**Rationale:** Nhạc có stem cho phép tính chỉ số; concert thật thường không có
nguồn sạch. CrowdioSet có cả bản thu crowd thật và sing-along tổng hợp: phải ghi
đúng loại, không coi giọng tổng hợp là bản thu thật. Kiểm tra phép cộng stem vì
một số bài có sai lệch so với mixture phát hành.

**Alternatives:** Chỉ dùng concert thật: không có tham chiếu để tính SI-SDR.

**Sources:** [MUSDB18 mẫu 7 giây](https://zenodo.org/records/3270814),
[MUSDB18-HQ](https://sigsep.github.io/datasets/musdb.html),
[CrowdioSet](https://huggingface.co/datasets/enricguso/crowdioset),
[PaRIRset](https://huggingface.co/datasets/enricguso/parirset),
[Live Music Archive](https://archive.org/details/etree).
MUSDB có thể cần xin quyền truy cập; CrowdioSet có giấy phép riêng từng tệp.

## Giảm crowd và đánh giá

**Decision:** Dùng spectral gate: ước lượng mức nhiễu theo tần số từ mẫu crowd
tùy chọn hoặc phân vị thấp theo thời gian của đầu ra, làm mượt và đặt mức sàn
cho mask. Chọn tham số trên validation; lưu đầu ra gốc và sau xử lý.

**Rationale:** Dễ giải thích và không cần huấn luyện mạng giảm crowd; không đảm
bảo tách được tiếng cổ vũ thay đổi nhanh hoặc hát cùng giai điệu ca sĩ.

**Alternatives:** Nguồn crowd thật trong mix như oracle làm đầu vào ngầm: không
phù hợp dữ liệu thật; mạng giảm crowd riêng: ngoài phạm vi.

Tạo gain crowd bằng `RMS(music)/RMS(crowd) * 10^(-SNR/20)` trên cùng mẫu/kênh.
Với SI-SDR stereo, trừ trung bình từng kênh rồi nối kênh để tính một hệ số chiếu
chung. Tính theo nguồn và đoạn, giữ căn chỉnh, loại/đếm tham chiếu im lặng; không
tự tối ưu dịch thời gian. Lấy Δ sau trừ trước và báo cáo theo SNR. Nguồn tham
chiếu và mix dùng cùng hệ số chống clipping.

**Sources:** [SI-SDR](https://arxiv.org/abs/1811.02508),
[Spectral gating](https://github.com/timsainb/noisereduce).
