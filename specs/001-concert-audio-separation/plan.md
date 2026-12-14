# Implementation Plan: Tách âm thanh concert

> **Cập nhật phạm vi (2026-12-14):** nhánh `main` chỉ giữ luồng cascade (model crowd rồi BS-RoFormer, ba nguồn giọng/nhạc nền/khán giả). Spleeter, BS-RoFormer tách trực tiếp, spectral gate và notebook nằm ở nhánh `legacy/direct-pipelines`. Tài liệu này là kế hoạch ban đầu nên còn mô tả các luồng đó; xem `README.md` và `FLOW.md` ở thư mục gốc cho trạng thái hiện tại.

**Branch**: Không có Git branch | **Date**: 2026-12-08 | **Spec**: [spec.md](spec.md)

**Input**: Đặc tả `specs/001-concert-audio-separation/spec.md`.

## Summary

Làm một quy trình tối thiểu tách **giọng hát** và **nhạc nền**: kiểm tra phép
biến đổi âm thanh trước, dùng Spleeter 2-stems pretrained trên Colab, rồi so sánh với
BS-RoFormer pretrained. Nhóm tự triển khai và giải thích DSP. Giữ bản âm thanh
trước/sau giảm tiếng khán giả và đo riêng ảnh hưởng của bước này.

## Technical Context

**Language/Version**: Python 3.10–3.12; chọn bản có sẵn trên Colab và ghi lại khi chạy.

**Primary Dependencies**: PyTorch, NumPy, SciPy, SoundFile; backend BS-RoFormer từ
Music-Source-Separation-Training (MSST), cài đúng phiên bản sau khi kiểm tra tương thích.
Thêm FFmpeg khi cần đọc MP3. Không tự viết lại BS-RoFormer.

**Storage**: Tệp WAV cục bộ hoặc Google Drive; dữ liệu nguồn, trọng số và kết quả
được lưu ngoài mã nguồn. Colab có thể mất dữ liệu phiên; lưu checkpoint và kết quả lên Drive.

**Testing**: Không mặc định viết bộ test tự động. Các phép kiểm chứng DSP và thí
nghiệm được yêu cầu trong đặc tả vẫn phải thực hiện và ghi kết quả thật.

**Target Platform**: Google Colab cho suy luận và thí nghiệm; Python trên Colab hoặc máy cá nhân
cho suy luận và dòng lệnh. GPU Colab không được bảo đảm; ghi thiết bị thực tế.

**Project Type**: Chương trình xử lý âm thanh ngoại tuyến, có notebook và dòng lệnh.

**Performance Goals**: Ghi thời gian xử lý cùng một đoạn trên cùng thiết bị; chưa
đặt yêu cầu chạy thời gian thực. Không giả định phần cứng 4 GB đủ cho mọi checkpoint.

**Constraints**: Kiểm tra DSP khởi điểm 44,1 kHz, Hann 2.048, hop 512; mỗi model
giữ đúng cấu hình checkpoint. Chỉ tích hợp DSP tự viết khi xác minh tương thích.
Ưu tiên WAV/FLAC, hỗ trợ MP3 qua giải mã khi có FFmpeg.

**Scale/Scope**: Hai mô hình, hai nguồn và bốn điều kiện crowd; ưu tiên một đoạn
có tham chiếu và cặp âm thanh trước/sau nếu thời gian không cho phép chạy đủ ma trận.

## Constitution Check

**Trước và sau thiết kế: Đạt.**

- Dùng U-Net pretrained, thư viện hiện có và mặt nạ giảm nhiễu đơn giản; không thêm giao diện web.
- Có kiểm chứng thực nghiệm theo yêu cầu đề tài, không bắt buộc viết test tự động.
- Ghi chú mã và tài liệu ngắn, giải thích từng bước cho người mới.
- Khi implement thay đổi flow, tạo hoặc cập nhật `FLOW.md` cùng thay đổi.
- Trước mỗi yêu cầu implement, thông báo tên và tổng số file dự kiến, kể cả tài liệu;
  hướng tới tối đa 5 file. Nếu cần nhiều hơn, thông báo trước và mô tả vai trò từng file;
  cập nhật danh sách nếu phát sinh, không chia giả tạo để né thông báo.

## Project Structure

### Documentation (this feature)

```text
specs/001-concert-audio-separation/
├── spec.md
├── plan.md
├── research.md
├── data-model.md
├── contracts/cli.md
├── quickstart.md
└── tasks.md                   # tạo ở bước speckit-tasks
```

### Source Code (repository root)

```text
audio.py                       # đọc/ghi, STFT, iSTFT, dựng mix, giảm crowd, SI-SDR
model.py                       # nạp U-Net và BS-RoFormer pretrained
run.py                         # dòng lệnh và quy trình suy luận dùng chung
concert_colab.ipynb            # từng bước chạy Colab, dùng lại các file Python
requirements.txt               # thư viện tối thiểu
FLOW.md                        # mô tả flow; cập nhật khi flow thay đổi
README.md                      # hướng dẫn ngắn để bắt đầu
```

**Structure Decision**: Dự kiến **7 file triển khai/tài liệu** ở thư mục gốc,
không tính dữ liệu và kết quả chạy. Vì vượt 5 file, phải thông báo trước khi
implement và mô tả từng file như trên. Không thêm file nếu không có mục đích rõ ràng.
Nếu phạm vi thực tế khác, cập nhật danh sách và số lượng trước khi sửa.

## Implementation Approach

1. Chuẩn bị một vài đoạn MUSDB18 7 giây có stem và một vài mẫu crowd hợp lệ từ
   CrowdioSet. Giữ tách train/validation/test theo bài và bản thu crowd; không
   mặc định tải MUSDB18-HQ đầy đủ. Kiểm tra quyền sử dụng và ghi nguồn.
2. Tự xây dựng STFT/iSTFT, thử mặt nạ bằng 1 trước khi tách; lưu cách tính và
   kết quả sai số, điều kiện chồng lấp, số mẫu trước/sau. Xác minh tương thích
   cấu hình checkpoint trước khi dùng các bước này trong suy luận U-Net.
3. Tạo nhạc nền tham chiếu bằng tổng `drums + bass + other`. Nếu dùng cùng đáp
   ứng vang, áp lên từng stem trước khi cộng; thêm crowd ở SNR −5/0/+5 dB và tạo
   thêm mẫu không crowd. Cùng một hệ số chống clipping áp cho mix và cả hai nguồn.
4. Dùng Spleeter 2-stems pretrained; xác minh quyền sử dụng, trọng số, backend
   pt-spleeter và giao diện cho DSP tự viết trước khi tích hợp. Giữ cấu hình
   44,1 kHz, 4.096/1.024 của checkpoint và ghi cách tạo hai nguồn; không train.
5. Nạp checkpoint viperx qua backend tương thích và giữ cấu hình của checkpoint.
   Model trả vocals; instrumental = mix − vocals, có thể còn crowd. Chạy hai mô
   hình trên cùng các đoạn, ghi rõ khác biệt dữ liệu huấn luyện và cách tạo nguồn.
6. Lưu hai nguồn thô, sau đó áp spectral gate bảo thủ cho từng nguồn. Nếu có đoạn
   chỉ chứa crowd, dùng nó ước lượng phổ nhiễu; nếu không, ước lượng từ chính
   nguồn đầu ra. Giữ mặt nạ và tham số cố định theo validation; không dùng crowd
   tham chiếu làm đầu vào ngầm. Gate có thể làm mất nhạc hoặc không giảm crowd.
7. Tính SI-SDR từng nguồn và ΔSI-SDR sau − trước, đo thời gian cùng thiết bị;
   nghe một vài đoạn concert thật và ghi lỗi. Lưu kết quả thực tế, các ô chưa chạy
   và ít nhất một cặp tệp âm thanh. Mốc +1 dB là mục tiêu, không phải kết quả.

## Complexity Tracking

Không có vi phạm cần biện minh. Thiết kế dùng 7 file vì có hai giao diện, model,
DSP và tài liệu bắt buộc; đã công bố trước và sẽ thông báo lại trước khi implement.
