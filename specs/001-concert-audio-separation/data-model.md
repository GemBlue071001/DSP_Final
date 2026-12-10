# Data Model: Tách âm thanh concert

Đây là các tệp và thông tin cần lưu, không yêu cầu cơ sở dữ liệu.

| Đối tượng | Trường chính | Quy tắc |
|---|---|---|
| Bài/stem | ID bài, split, nguồn, vocals, drums, bass, other | Train/validation/test theo bài; giữ bản quyền và nguồn. |
| Crowd | ID bản ghi, split, đường dẫn, loại thật/tổng hợp, giấy phép | Không dùng cùng bản thu gốc qua các split. |
| Mẫu mô phỏng | ID bài, đoạn bắt đầu/độ dài, RIR, SNR hoặc không crowd, seed | Nhạc nền là tổng ba stem; lưu tham chiếu sau cùng vang và gain với mix. |
| Kết quả tách | ID mẫu, model, checkpoint, cấu hình, vocals/instrumental thô và sau xử lý | Hai nguồn cùng độ dài; BS-RoFormer tạo instrumental bằng phần dư. |
| Báo cáo | ID mẫu, model, nguồn, SNR, SI-SDR trước/sau, Δ, thời gian, thiết bị, ghi chú | Không có SI-SDR khi thiếu hoặc tham chiếu im lặng; ghi lý do và số đoạn loại. |

## Quy ước tín hiệu

- Làm việc ở 44,1 kHz; giữ stereo. Với đầu vào mono và checkpoint stereo, nhân
  đôi kênh trước suy luận rồi trả về mono theo quy tắc được ghi rõ.
- Lưu WAV cho đo chỉ số, giữ cùng tỉ lệ và độ dài; không dùng bản cân bằng âm
  lượng chỉ để nghe làm đầu vào chấm điểm.
- Khi SNR hữu hạn, crowd phải có năng lượng khác 0. Không crowd là điều kiện riêng.
- Đoạn quá ngắn cần padding phù hợp; ghi lỗi tệp không hợp lệ, không âm thầm bỏ qua.
