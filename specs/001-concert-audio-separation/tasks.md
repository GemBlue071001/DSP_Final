# Tasks: Tách âm thanh concert

> **Cập nhật phạm vi (2026-12-14):** nhánh `main` chỉ giữ luồng cascade (model crowd rồi BS-RoFormer, ba nguồn giọng/nhạc nền/khán giả). Spleeter, BS-RoFormer tách trực tiếp, spectral gate và notebook nằm ở nhánh `legacy/direct-pipelines`. Tài liệu này là kế hoạch ban đầu nên còn mô tả các luồng đó; xem `README.md` và `FLOW.md` ở thư mục gốc cho trạng thái hiện tại.

**Đầu vào**: [spec.md](spec.md), [plan.md](plan.md), [research.md](research.md),
[data-model.md](data-model.md), [hợp đồng dòng lệnh](contracts/cli.md) và
[quickstart.md](quickstart.md).

**Quy ước**: `[P]` nghĩa là có thể làm song song sau khi các việc phụ thuộc đã
hoàn thành, với điều kiện không sửa cùng file. `[US1]`, `[US2]`, `[US3]` là ba
nhóm yêu cầu trong đặc tả. Kiểm chứng tín hiệu và thí nghiệm là yêu cầu của đề tài;
không mặc định tạo bộ kiểm thử tự động.

**Trước mỗi yêu cầu implement**: Thông báo toàn bộ file dự kiến tạo/sửa và tổng
số, kể cả tài liệu. Hướng tới tối đa 5 file; nếu nhiều hơn, nêu lý do và vai trò
từng file trước khi làm. Cập nhật danh sách nếu phát sinh; không chia giả tạo để
né thông báo. Kế hoạch toàn bộ hiện dự kiến 7 file ở gốc như [plan.md](plan.md).

## Phase 1: Chuẩn bị

**Mục tiêu**: Có môi trường và hướng dẫn ban đầu, không tải toàn bộ dữ liệu.

- [X] T001 [P] Tạo `requirements.txt` với Python packages tối thiểu cho PyTorch, NumPy, SciPy, SoundFile và backend BS-RoFormer tương thích; ghi cách xử lý FFmpeg cho MP3 trong `README.md` ở bước tài liệu.
- [X] T002 [P] Tạo `FLOW.md` ngắn mô tả luồng dự kiến: dữ liệu → STFT → tách hai nguồn → tùy chọn giảm crowd → WAV và đánh giá; cập nhật cùng mỗi thay đổi flow sau này.
- [X] T003 Tạo `concert_colab.ipynb` với các ô giới thiệu, kiểm tra Python/GPU, cài `requirements.txt`, cấu hình đường dẫn dữ liệu và lưu kết quả/checkpoint lên Google Drive; không giả định Colab luôn có GPU.
- [X] T004 Thêm hướng dẫn trong `concert_colab.ipynb` để chọn một số đoạn MUSDB18 7 giây, tệp CrowdioSet và bản concert thật phù hợp; ghi nguồn, giấy phép, split và lưu tệp ngoài mã nguồn; không giả định đã được cấp quyền tải.

## Phase 2: Nền tảng DSP và dữ liệu

**Mục tiêu**: Chuẩn bị âm thanh đúng và kiểm tra tái tạo trước khi tách nguồn.

- [X] T005 Tạo `audio.py` để đọc WAV/FLAC, hỗ trợ MP3 khi có bộ giải mã, chuyển 44,1 kHz, giữ mono/stereo, ghi WAV và báo lỗi rõ với tệp không hợp lệ.
- [X] T006 Thêm STFT/iSTFT vào `audio.py` với Hann tuần hoàn, FFT/cửa sổ 2.048, hop 512, `center=True`, phổ phức, padding cho đoạn ngắn và khôi phục đúng số mẫu đầu vào.
- [X] T007 Thêm ô vào `concert_colab.ipynb` chạy mask bằng 1, kiểm tra NOLA (`noverlap=1536`), biên, số mẫu và sai số RMS/lớn nhất; ghi kết quả thực tế trước khi tách nguồn và sửa nếu tái tạo bất thường.
- [X] T008 Thêm vào `audio.py` cách tạo instrumental = drums + bass + other, áp cùng RIR cho các nguồn nhạc khi dùng vang, căn độ dài/kênh và áp cùng hệ số chống clipping lên mix và hai tham chiếu.
- [X] T009 Thêm vào `audio.py` cách trộn crowd ở −5, 0, +5 dB bằng RMS trên cùng đoạn/kênh và tạo điều kiện không crowd; ghi seed, đoạn, split và nguồn crowd, xử lý crowd im lặng bằng lỗi rõ ràng.
- [X] T010 Thêm ô trong `concert_colab.ipynb` chọn train/validation/test theo bài và bản ghi crowd trước khi trộn; tạo ít nhất một đoạn mô phỏng có hai tham chiếu sau vang và lưu thông tin điều kiện, không dùng test để chọn tham số.

## Phase 3: User Story 1 — Tách giọng hát và nhạc nền (P1)

**Mục tiêu**: Hai model độc lập, cùng hai đầu ra và có thể dùng qua notebook hoặc dòng lệnh.

**Kiểm chứng độc lập**: Sau T007 và khi có dữ liệu/trọng số hợp lệ, chạy cùng một
đoạn có tham chiếu bằng từng model; mỗi model xuất vocals và instrumental cùng
độ dài, ghi cách tạo instrumental. Thử cùng cấu hình bằng notebook và dòng lệnh.

- [X] T011 [US1] Kiểm tra Spleeter 2-stems và backend pt-spleeter: nguồn, giấy phép, tải/chuyển trọng số, cấu hình, cách tạo hai nguồn và khả năng chạy Colab; ghi kết quả thực tế.
- [X] T012 [US1] Tạo `model.py` nạp Spleeter 2-stems pretrained, giữ cấu hình gốc 44,1 kHz và 4.096/1.024; tích hợp STFT/iSTFT tự viết khi đã xác minh tương thích, không huấn luyện model.
- [X] T013 [US1] Thêm vào `concert_colab.ipynb` hướng dẫn chuẩn bị checkpoint Spleeter và cấu hình phù hợp, ghi nguồn, phiên bản và thiết bị thực tế; chưa báo kết quả khi chưa chạy.
- [X] T014 [US1] Tích hợp trong `model.py` backend MSST và checkpoint viperx có YAML gốc; giữ cấu hình checkpoint, xử lý mono/stereo theo `data-model.md`, tạo instrumental = mix − vocals và nêu nguy cơ còn crowd.
- [X] T015 [US1] Kiểm tra nguồn, giấy phép, khả năng tải và tương thích của checkpoint/YAML dự kiến; ghi kết quả thực tế và cách cài backend vào `README.md`, không chia sẻ lại trọng số khi chưa rõ quyền.
- [X] T016 [US1] Tạo lệnh `separate` trong `run.py` theo `contracts/cli.md`: nhận input, model, checkpoint, YAML khi cần, output-dir; lưu `vocals_raw.wav` và `instrumental_raw.wav`, lỗi trả mã khác 0.
- [X] T017 [US1] Thêm ô vào `concert_colab.ipynb` gọi cùng quy trình tách trong `run.py`; chạy một đoạn qua hai model và dòng lệnh khi đủ tài nguyên, ghi lại các phần chưa chạy thay vì tự điền kết quả.
  Colab đã chạy cả hai model trên cùng mẫu validation trong `results/comparison/20261210_084026_699473`.

## Phase 4: User Story 2 — Giảm tiếng khán giả và đo tác động (P1)

**Mục tiêu**: Giữ nguyên đầu ra thô và so sánh trước/sau một bước xử lý đơn giản.

**Kiểm chứng độc lập**: Dùng một cặp nguồn đã tách hoặc một đầu ra thô có sẵn,
chạy có/không có mẫu crowd riêng; giữ đúng cùng đoạn trước/sau và tính ΔSI-SDR
theo nguồn khi có tham chiếu, gồm ít nhất một điều kiện không crowd khi có dữ liệu.

- [X] T018 [US2] Thêm spectral gate bảo thủ vào `audio.py`: ước lượng phổ nhiễu từ mẫu crowd được cấp hoặc phân vị thấp của chính nguồn, làm mượt mask, đặt mức sàn và dùng tham số đã chọn trên validation; không dùng crowd tham chiếu ngầm.
- [X] T019 [US2] Thêm vào `run.py` tùy chọn `--reduce-crowd` và `--crowd-sample`; giữ hai tệp raw, lưu thêm `vocals_clean.wav` và `instrumental_clean.wav`, ghi rõ có dùng mẫu crowd không và xử lý tham số sai.
- [X] T020 [US2] Thêm SI-SDR vào `audio.py`: trừ trung bình từng kênh, nối kênh, dùng một hệ số chiếu, giữ căn chỉnh, đánh dấu/đếm tham chiếu im lặng và tính Δ = sau − trước cho từng nguồn.
- [X] T021 [US2] Thêm ô trong `concert_colab.ipynb` so sánh đầu ra cùng bộ tách trước/sau gate trên một đoạn có tham chiếu, gồm trường hợp có/không có mẫu crowd; lưu cặp WAV, điểm và điều kiện thực tế.
- [ ] T022 [US2] Thêm vào `concert_colab.ipynb` phép đo điều kiện không crowd để ghi ΔSI-SDR và nghe dấu hiệu mất giọng hoặc nhạc cụ; điều chỉnh gate chỉ trên validation rồi khóa tham số trước đánh giá cuối.
  Đã đo một đoạn validation không crowd và chọn tham số sơ bộ; chưa có ghi chú nghe của người dùng.

## Phase 5: User Story 3 — Đánh giá và báo cáo (P2)

**Mục tiêu**: Ghi lại kết quả có thể giải thích, không nhầm mô phỏng với concert thật.

**Kiểm chứng độc lập**: Xem notebook có ma trận và kết quả thực của ít nhất một
đoạn mô phỏng, sai số tái tạo cùng cặp WAV; các đoạn thật chỉ có ghi chú nghe khi
đã thực sự nghe, không có SI-SDR khi thiếu tham chiếu.

- [X] T023 [US3] Thêm vào `concert_colab.ipynb` bảng ma trận hai model × bốn điều kiện crowd × trước/sau, ghi SI-SDR từng nguồn, Δ, checkpoint, trạng thái đã/chưa chạy và giới hạn khác biệt tạo instrumental.
- [X] T024 [US3] Thêm vào `run.py` ghi thời gian, thời lượng, thiết bị và bước xử lý cho các cấu hình đã chạy; trong `concert_colab.ipynb` chỉ so sánh thời gian đo trên cùng thiết bị.
- [ ] T025 [US3] Thêm ô trong `concert_colab.ipynb` nghe theo cặp vài đoạn concert thật phù hợp, ghi mất ca sĩ khi khán giả hát theo, mất trống, âm kim loại hoặc rò crowd nếu nghe thấy; không tính SI-SDR nếu thiếu tham chiếu.
  Đã thêm ô nghe và ghi chú; chưa có nhận xét nghe concert thật.
- [X] T026 [US3] Tổng hợp trong `concert_colab.ipynb` báo cáo cuối: tên checkpoint, ma trận, kết quả ít nhất một đoạn có tham chiếu, sai số tái tạo, thời gian và đường dẫn cặp WAV trước/sau; ghi các ô chưa chạy và coi +1 dB là mục tiêu.

## Phase 6: Tài liệu và hoàn thiện

- [X] T027 Cập nhật `FLOW.md` khớp luồng thực tế, bao gồm hai cách tạo instrumental, mẫu crowd tùy chọn và bước lưu bản thô/sau xử lý.
- [X] T028 Cập nhật `README.md` ngắn gọn bằng tiếng Việt: chuẩn bị dữ liệu/Colab, chạy notebook và dòng lệnh, ý nghĩa đầu ra, sai số/đánh giá, giới hạn và link `FLOW.md`; không ghi kết quả chưa chạy.

## Dependencies & Execution Order

- Phase 1 → T005–T007. **T007 phải hoàn thành trước khi tách nguồn**; việc
  thực hiện phụ thuộc dữ liệu và quyền truy cập Colab thực tế.
- T008–T010 chuẩn bị mix và split cho đánh giá. T011–T013 tích hợp U-Net pretrained;
  T014–T017 tích hợp model đối chiếu và hai giao diện.
- T018 và T020 có thể bắt đầu khi `audio.py` nền tảng đã ổn định, nhưng vì cùng
  sửa một file, thực hiện lần lượt. T019 phụ thuộc T016 và T018; T021–T022 cần
  đầu ra thô/tham chiếu và T018–T020. Có thể dùng đầu ra hợp lệ đã có để kiểm
  chứng US2; so sánh chính thức dùng đầu ra của US1.
- US3 cần kết quả từ US1 và US2; nếu thiếu tài nguyên, ghi rõ từng phần chưa chạy.
  T027–T028 hoàn thiện tài liệu sau khi biết flow thực tế; cập nhật `FLOW.md` ngay
  trong các thay đổi flow, không chờ đến cuối.

## Parallel Opportunities

- **US1**: Sau T007, chuẩn bị U-Net trong `model.py` và dữ liệu/ghi chú trong
  `concert_colab.ipynb` có thể tiến hành độc lập nếu không sửa cùng file.
- **US2**: Sau nền tảng, tìm và nghe mẫu crowd phù hợp độc lập với việc xây dựng
  gate; T018 và T020 vẫn làm tuần tự vì cùng sửa `audio.py`.
- **US3**: Sau khi có đầu ra, nghe concert và rà soát bảng đo có thể chia cho
  các thành viên; chỉ một người cập nhật `concert_colab.ipynb` tại một thời điểm.

## Implementation Strategy

1. Ưu tiên Phase 1–2 để hiểu dữ liệu và chứng minh tái tạo trước khi tách.
2. MVP: hoàn thành US1 trên một đoạn hợp lệ với U-Net và checkpoint đối chiếu,
   xuất hai nguồn. Đây chưa bao gồm mục tiêu giảm crowd của báo cáo cuối.
3. Bổ sung US2 để có một cặp trước/sau cùng chỉ số, rồi US3 để báo cáo và nghe.
4. Khi thiếu thời gian, bảo đảm kết quả tối thiểu theo đặc tả và ghi rõ ma trận
   chưa hoàn thành; không biến mục tiêu +1 dB thành kết quả giả định.

## Feature sau khi hoàn thành các task hiện tại

- [ ] T029 So sánh DSP giảm crowd trước model với hai trường hợp: không giảm
  crowd và giảm crowd sau model. Giữ cùng bản trộn, model, checkpoint và tham
  chiếu; đánh giá SI-SDR từng nguồn, thời gian và nghe thử ở điều kiện có/không
  có crowd. Chọn tham số trên validation và giữ cố định khi đánh giá test.
  Thực hiện sau khi hoàn thành T001–T028; cập nhật `FLOW.md` khi triển khai.
