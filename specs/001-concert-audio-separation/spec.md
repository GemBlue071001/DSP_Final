# Feature Specification: Tách âm thanh concert

> **Cập nhật phạm vi (2026-12-14):** nhánh `main` chỉ giữ luồng cascade (model crowd rồi BS-RoFormer, ba nguồn giọng/nhạc nền/khán giả). Spleeter, BS-RoFormer tách trực tiếp, spectral gate và notebook nằm ở nhánh `legacy/direct-pipelines`. Tài liệu này là kế hoạch ban đầu nên còn mô tả các luồng đó; xem `README.md` và `FLOW.md` ở thư mục gốc cho trạng thái hiện tại.

**Feature Branch**: Không tạo branch

**Created**: 2026-12-08

**Status**: Draft

**Input**: Đề cương nghiên cứu và góp ý thu gọn của giảng viên cho kế hoạch hai tuần.

## Clarifications

### Session 2026-12-09

- Q: Chuẩn bị nhạc khi bản MUSDB18-HQ quá lớn? → A: Bắt đầu bằng các đoạn MUSDB18 7 giây, ưu tiên bản WAV; ghi rõ nguồn và giới hạn của bản mẫu, có thể dùng HQ đầy đủ về sau.
- Q: Chọn U-Net pretrained nào? → A: Dùng Spleeter 2-stems; nhóm tự triển khai và giải thích DSP, không tự huấn luyện model.
- Q: Có tự huấn luyện U-Net không? → A: Không; dùng U-Net pretrained. Nhóm tự triển khai và giải thích DSP, so sánh với BS-RoFormer pretrained.

### Session 2026-12-08

- Q: Dùng nguồn dữ liệu nhạc có stem nào? → A: Ban đầu chọn MUSDB18-HQ; dùng bản mẫu 7 giây trước theo quyết định ngày 2026-12-09. Tiếng khán giả và concert thật cần nguồn bổ sung.
- Q: Tìm nguồn tiếng khán giả và concert thật ở đâu? → A: Ưu tiên tìm nguồn công khai; CrowdioSet và Live Music Archive là các nguồn dự kiến cần kiểm tra trước khi dùng.
- Q: Có cần cung cấp đoạn chỉ chứa tiếng khán giả để giảm crowd? → A: Có thể cung cấp thêm, nhưng không bắt buộc; khi không có, hệ thống tự ước lượng thông tin cần thiết.
- Q: Huấn luyện mô hình ở đâu? → A: Ban đầu dự kiến huấn luyện trên Colab; thay bằng suy luận pretrained theo quyết định ngày 2026-12-09.
- Q: Sử dụng chương trình qua giao diện nào? → A: Hỗ trợ notebook Colab và dòng lệnh.

## User Scenarios & Testing *(mandatory)*

Các phép kiểm tra dưới đây là thí nghiệm nghiên cứu và kiểm chứng tín hiệu được
yêu cầu cho báo cáo; không mặc định yêu cầu bộ kiểm thử tự động.

### User Story 1 - Tách hai nguồn âm nhạc (Priority: P1)

Nhóm nghiên cứu xử lý một bản ghi để thu được giọng hát và nhạc nền, rồi so sánh
hai mô hình đã huấn luyện sẵn.

**Why this priority**: Đây là chức năng chính và là cơ sở cho các thí nghiệm.

**Independent Test**: Xử lý một đoạn mô phỏng có tham chiếu bằng từng mô hình;
kiểm tra hai đầu ra, độ dài và phương pháp tạo nhạc nền.

**Acceptance Scenarios**:

1. **Given** một bản trộn hợp lệ, **When** chạy Spleeter 2-stems pretrained, **Then** thu được
   giọng hát và nhạc nền; ghi rõ checkpoint và cách tạo từng đầu ra.
2. **Given** cùng bản trộn, **When** chạy checkpoint BS-RoFormer đã chọn,
   **Then** thu được giọng hát và nhạc nền, trong đó nhạc nền bằng bản trộn trừ
   giọng hát ước lượng; ghi rõ phần dư có thể chứa tiếng khán giả.
3. **Given** một đoạn có nguồn tham chiếu, **When** so sánh hai mô hình,
   **Then** báo cáo quy tắc tạo từng nguồn, cấu hình và giới hạn so sánh.
4. **Given** dữ liệu và mô hình phù hợp, **When** chạy qua notebook Colab hoặc
   dòng lệnh với cùng cấu hình, **Then** cả hai cách đều hỗ trợ tách hai nguồn.

### User Story 2 - Kiểm chứng tái tạo và giảm tiếng khán giả (Priority: P1)

Nhóm kiểm tra phép biến đổi và tái tạo trước khi tách nguồn, sau đó đo tác động
riêng của mặt nạ giảm tiếng khán giả trên cùng đầu ra của một bộ tách cố định.

**Why this priority**: Cần phân biệt lỗi tái tạo với tác động của bước giảm crowd.

**Independent Test**: Chạy tái tạo mặt nạ bằng 1 và so sánh theo cặp trước/sau
giảm crowd trên một đoạn mô phỏng có tham chiếu.

**Acceptance Scenarios**:

1. **Given** tín hiệu đầu vào hợp lệ, **When** tái tạo với mặt nạ bằng 1,
   **Then** ghi kết quả kiểm tra điều kiện chồng lấp, độ dài đầu vào/đầu ra và
   sai số tái tạo đã định nghĩa trước; phép kiểm tra hoàn tất trước khi tách nguồn.
2. **Given** đầu ra thô của cùng bộ tách trên cùng đoạn, **When** bật hoặc tắt
   mặt nạ giảm crowd đơn giản, **Then** lưu cả hai phiên bản và tính SI-SDR theo
   nguồn cùng chênh lệch sau trừ trước.
3. **Given** đoạn không có tiếng khán giả, **When** áp cùng mặt nạ, **Then** ghi
   thay đổi SI-SDR và nghe tìm dấu hiệu mất giọng hoặc nhạc cụ.
4. **Given** bản ghi có hoặc không kèm đoạn chỉ chứa crowd, **When** bật giảm
   crowd, **Then** hệ thống dùng đoạn được cung cấp nếu có; nếu không thì tự ước
   lượng thông tin cần thiết từ tín hiệu đang xử lý.

### User Story 3 - Đánh giá và trình bày kết quả (Priority: P2)

Nhóm lập ma trận thí nghiệm gọn, đánh giá các đoạn mô phỏng có tham chiếu và
nghe so sánh một số đoạn concert thật để trình bày kết quả và hạn chế.

**Why this priority**: Báo cáo phải cho thấy cả chất lượng đo được và lỗi nghe được.

**Independent Test**: Kiểm tra báo cáo, bảng đo và cặp âm thanh từ ít nhất một
đoạn mô phỏng; kiểm tra ghi chú nghe nếu có đoạn concert thật.

**Acceptance Scenarios**:

1. **Given** các đoạn mô phỏng, **When** hoàn tất các cấu hình đã chạy, **Then**
   báo cáo SI-SDR từng nguồn, chênh lệch trước/sau giảm crowd và thời gian xử lý
   đo trên cùng thiết bị; ghi rõ các cấu hình chưa chạy.
2. **Given** các đoạn concert thật không có stem tham chiếu, **When** nghe theo
   cặp trước/sau, **Then** ghi nhận mất giọng khi khán giả hát theo, mất trống,
   âm sắc kim loại và các lỗi nghe được; không gán điểm SI-SDR thiếu tham chiếu.
3. **Given** bản báo cáo cuối kỳ, **When** đối chiếu sản phẩm, **Then** tìm thấy
   ma trận thu gọn, checkpoint dự kiến, ít nhất một kết quả mô phỏng có tham
   chiếu, sai số tái tạo và cặp tệp trước/sau giảm crowd.

### Edge Cases

- Khán giả hát cùng giai điệu có thể bị giữ lại hoặc mất cùng giọng ca sĩ; mô tả
  bằng nghe thử, không khẳng định tách hoàn toàn.
- Nhạc nền lấy bằng phần dư có thể chứa crowd và lỗi tách; không coi phần dư là
  nguồn crowd hay nhạc nền sạch.
- Tín hiệu có clipping, quá ngắn, im lặng hoặc gần im lặng cần được ghi nhận;
  không báo cáo SI-SDR không xác định như một điểm hợp lệ. Ghi số đoạn bị loại.
- Đầu vào, tham chiếu và đầu ra phải được căn chỉnh độ dài, kênh và tần số lấy
  mẫu; lỗi đọc tệp hoặc thiếu nguồn tham chiếu phải được báo rõ.
- Nếu thiếu tài nguyên hoặc dữ liệu, báo cáo cấu hình chưa chạy và kết quả từng
  phần; không trình bày mục tiêu hoặc cấu hình dự kiến như kết quả thực nghiệm.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: Hệ thống MUST xử lý bản ghi âm ngoại tuyến và xuất hai nguồn: giọng
  hát và nhạc nền. Ưu tiên WAV/FLAC; MP3 có thể dùng sau khi giải mã.
- **FR-002**: Nhóm MUST dùng Spleeter 2-stems pretrained và checkpoint BS-RoFormer pretrained;
  hai mô hình chạy độc lập trên cùng đoạn đánh giá, không tự huấn luyện U-Net.
- **FR-003**: Nhóm MUST tự triển khai, kiểm chứng và giải thích STFT/iSTFT và các
  bước DSP tích hợp với Spleeter theo cấu hình checkpoint. Spleeter dự kiến tạo
  riêng vocals và accompaniment bằng hai U-Net; kiểm chứng quy trình tích hợp và
  ghi nhận nguy cơ crowd còn trong từng đầu ra.
- **FR-004**: Checkpoint BS-RoFormer dự kiến là `model_bs_roformer_ep_317_sdr_12.9755.ckpt`
  của viperx, với [cấu hình đi kèm](https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/main/configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml)
  và [nguồn trọng số](https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/model_bs_roformer_ep_317_sdr_12.9755.ckpt).
  Đây là checkpoint hướng giọng hát; nhạc nền được tính bằng bản trộn trừ giọng
  hát. Ghi rõ quy tắc của từng model, nguy cơ crowd trong phần dư, nguồn và phiên bản
  checkpoint; xác minh khả năng tải, quyền sử dụng và tương thích khi tích hợp.
- **FR-005**: Trước khi tách nguồn, nhóm MUST kiểm tra STFT–iSTFT với mặt
  nạ bằng 1, điều kiện chồng lấp tương ứng, độ dài và sai số tái tạo. Cấu hình
  khởi điểm: 44,1 kHz, cửa sổ Hann 2.048 mẫu và bước nhảy 512 mẫu. Lưu quy tắc
  đệm/biên và công thức sai số để kết quả có thể kiểm tra lại.
- **FR-006**: Mỗi model MUST giữ cấu hình tiền xử lý, STFT và suy luận phù hợp
  checkpoint; cấu hình kiểm tra DSP 2.048/512 không tự động áp vào model. Cấu hình
  Spleeter 2-stems gốc là 44,1 kHz, cửa sổ 4.096 mẫu và bước nhảy 1.024 mẫu.
- **FR-007**: Khi khảo sát riêng vai trò pha, nhóm MUST dùng cùng phổ biên độ của
  nguồn tham chiếu, tái tạo một lần bằng pha bản trộn và một lần bằng pha nguồn;
  đây là phép phân tích tùy chọn, không quy toàn bộ chênh lệch mô hình cho pha.
- **FR-008**: Dữ liệu mô phỏng MUST có giọng hát và nhạc nền tham chiếu giữ cùng
  hiệu ứng vang như các thành phần tương ứng trong bản trộn. So sánh crowd ở SNR
  −5, 0, +5 dB và điều kiện không có crowd; SNR là tỉ số năng lượng tổng nhạc so
  với crowd trước hệ số chống clipping chung.
- **FR-009**: Để cô lập tác động giảm crowd, MUST giữ nguyên bộ tách, đầu vào và
  tham số, lưu đầu ra thô, rồi áp cùng mặt nạ giảm nhiễu đơn giản cho từng nguồn;
  lưu đầu ra sau xử lý song song. Có thể nhận thêm đoạn chỉ chứa crowd; khi không
  có, tự ước lượng thông tin cần thiết. Ghi rõ có sử dụng đoạn này hay không và
  chọn tham số trước khi đánh giá cuối; không dùng crowd tham chiếu của dữ liệu
  mô phỏng làm đầu vào ngầm cho trường hợp không cung cấp mẫu.
- **FR-010**: Trên dữ liệu có tham chiếu, MUST tính SI-SDR cho từng nguồn trước và
  sau xử lý và ΔSI-SDR = SI-SDR sau − SI-SDR trước trên cùng đoạn và nguồn. Căn
  chỉnh tín hiệu, giữ cùng quy ước tính và ghi các đoạn im lặng bị loại.
- **FR-011**: MUST ghi thời gian xử lý và thiết bị cho từng cấu hình được so sánh;
  đo trên cùng thiết bị và ghi rõ thời lượng đoạn, cách đo và những bước bao gồm.
- **FR-012**: Với concert thật, MUST chọn vài đoạn đại diện, nghe theo cặp trước/
  sau giảm crowd và ghi lỗi mất giọng, mất nhạc cụ, âm kim loại và rò crowd nếu có.
  Không dùng chỉ số có tham chiếu khi thiếu nguồn tham chiếu đáng tin cậy.
- **FR-013**: Báo cáo cuối kỳ MUST có ma trận thí nghiệm, tên checkpoint dự kiến,
  kết quả thực tế ít nhất một đoạn mô phỏng có tham chiếu, sai số tái tạo mặt nạ
  bằng 1 và ít nhất một cặp tệp âm thanh trước/sau giảm crowd.
- **FR-014**: Khi thay đổi luồng xử lý, MUST cập nhật `FLOW.md`; README có thể
  hướng dẫn ngắn gọn cách chạy, luồng, sai số và quy trình kiểm chứng.
- **FR-015**: MUST hỗ trợ notebook Google Colab cho suy luận và thí nghiệm, đồng
  thời hỗ trợ dòng lệnh để tách âm thanh. Hai cách dùng phải áp dụng cùng quy tắc
  xử lý và tạo cùng các loại đầu ra khi chọn cùng cấu hình.

### Ma trận thí nghiệm dự kiến

Trên cùng các đoạn mô phỏng, chạy hai bộ tách độc lập. Với mỗi bộ tách, so sánh
đầu ra thô và sau mặt nạ đơn giản ở bốn điều kiện crowd:

| Bộ tách | Crowd | Giảm crowd | Đầu ra và đánh giá |
|---------|-------|------------|--------------------|
| Spleeter 2-stems | Không có; −5, 0, +5 dB | Tắt / bật | Giọng hát, nhạc nền; SI-SDR từng nguồn, ΔSI-SDR và thời gian |
| BS-RoFormer | Không có; −5, 0, +5 dB | Tắt / bật | Giọng hát, nhạc nền; cùng chỉ số và thiết bị |

Tổng cộng 2 × 4 × 2 = 16 tổ hợp cấu hình/điều kiện; mỗi cặp tắt/bật dùng chung
một đầu ra tách đã lưu. Nếu giới hạn thời gian, ưu tiên ít nhất một đoạn có tham
chiếu và cặp tắt/bật để nộp; nêu rõ phần ma trận còn thiếu. Điều kiện không crowd
là đối chứng riêng, không gán giá trị SNR hữu hạn.

### Key Entities *(include if feature involves data)*

- **Bản trộn**: âm nhạc có hoặc không có crowd, với thông tin nguồn và điều kiện.
- **Nguồn tham chiếu**: giọng hát hoặc nhạc nền sau cùng hiệu ứng vang như bản
  trộn mô phỏng, không có crowd, dùng để chấm kết quả.
- **Kết quả tách**: giọng hát và nhạc nền thô/sau giảm crowd, gắn với mô hình,
  cách tạo nguồn, đoạn âm thanh và cấu hình xử lý.
- **Bản ghi thí nghiệm**: điều kiện crowd, chỉ số theo nguồn, thời gian, thiết bị,
  sai số tái tạo, ghi chú nghe và đường dẫn kết quả.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Mỗi mô hình đã chạy tạo đủ hai tệp nguồn có thời lượng khớp đầu
  vào sau quy tắc đệm/cắt được ghi lại; báo cáo mọi tệp xử lý thất bại.
- **SC-002**: Trước khi tách nguồn, ghi kết quả kiểm tra chồng lấp, độ dài và ít nhất
  một giá trị sai số tái tạo cho mặt nạ bằng 1; chưa giả định ngưỡng đạt cụ thể.
- **SC-003**: Báo cáo ít nhất một đoạn mô phỏng có tham chiếu với SI-SDR cho hai
  nguồn trước/sau, ΔSI-SDR theo nguồn và cặp tệp tương ứng; đánh dấu các ô ma trận
  chưa thực hiện. Mục tiêu nghiên cứu là trung vị ΔSI-SDR ≥ +1 dB ở −5 và 0 dB
  khi có đủ đoạn; đây không phải kết quả đã đạt hay điều kiện thay thế báo cáo.
- **SC-004**: Khi có đoạn concert thật, ghi ít nhất một so sánh nghe theo cặp và
  lỗi quan sát được; không tuyên bố kết quả nghe nếu chưa thực hiện.
- **SC-005**: Báo cáo cuối có đủ năm sản phẩm tại FR-013, kèm thời gian xử lý và
  mô tả thiết bị của các cấu hình đã đo.
- **SC-006**: Có thể tách một đầu vào hợp lệ bằng notebook và bằng dòng lệnh;
  mỗi cách xuất đủ hai loại nguồn theo cùng cấu hình.

## Assumptions

- Góp ý mới và khung thời gian hai tuần ưu tiên hơn kế hoạch tám tuần trong đề
  cương. HT-Demucs, tách từng nhạc cụ và huấn luyện mạng giảm crowd là mở rộng.
- Bắt đầu bằng bản mẫu MUSDB18 7 giây làm nguồn nhạc và stem tham chiếu, nếu kiểm
  tra được các nguồn cần thiết; MUSDB18-HQ đầy đủ có thể dùng sau. Bổ sung riêng tiếng crowd và
  bản thu concert thật. Nhóm xác minh quyền sử dụng và tài nguyên trước khi chạy.
  Giữ phân chia train/test theo bộ dữ liệu; lấy validation từ train. Chia theo bài
  hoặc bản ghi crowd để tránh rò rỉ; đánh dấu nếu không xác minh được dữ liệu
  checkpoint.
- Nguồn crowd dự kiến: [CrowdioSet](https://huggingface.co/datasets/enricguso/crowdioset),
  gồm các bản thu môi trường/sự kiện và giọng hát theo tổng hợp. Nguồn concert
  thật dự kiến: [Live Music Archive](https://archive.org/details/etree), chọn bản
  thu có thể nghe và có điều kiện sử dụng phù hợp. Chưa xác minh việc tải hoặc
  quyền sử dụng của các tệp cụ thể.
- Cả hai checkpoint dùng để suy luận trên Colab; không huấn luyện lại. Dữ liệu
  stem dùng tạo tham chiếu đánh giá; ghi thiết bị và nguy cơ trùng dữ liệu train.
- Có ít nhất một đoạn mô phỏng với tham chiếu và một bản ghi concert thật phù hợp;
  số đoạn phụ thuộc dữ liệu và thời gian. Ghi rõ nếu giả định không được đáp ứng.
- Thước đo +1 dB là mục tiêu cần kiểm chứng, không phải cam kết cải thiện hoặc
  bằng chứng rằng giảm crowd có ích. Nhạc nền phần dư có thể giữ cả crowd.
