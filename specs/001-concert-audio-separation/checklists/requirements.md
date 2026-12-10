# Specification Quality Checklist: Tách âm thanh concert

**Purpose**: Validate specification completeness and quality before planning
**Created**: 2026-12-08
**Feature**: [spec.md](../spec.md)

## Content Quality

- [x] Nội dung tập trung vào mục tiêu, phạm vi và giá trị nghiên cứu.
- [x] Các phần bắt buộc đã được điền và trình bày phù hợp với nhóm nghiên cứu.
- [x] Các thông số DSP, mô hình và checkpoint được giữ vì yêu cầu nghiên cứu nêu rõ; không quy định ngôn ngữ, framework hay API.

## Requirement Completeness

- [x] Không còn câu hỏi cần làm rõ để bắt đầu lập kế hoạch; các giả định được ghi lại.
- [x] Các yêu cầu có thể kiểm chứng; có điều kiện chấp nhận và trường hợp biên.
- [x] Tiêu chí thành công có thể đo hoặc kiểm tra; mục tiêu +1 dB không được trình bày như kết quả.
- [x] Phân biệt dữ liệu có tham chiếu với concert thật và tách riêng ảnh hưởng giảm crowd.
- [x] Phạm vi, phụ thuộc, giả định và giới hạn tài nguyên được xác định.

## Feature Readiness

- [x] Các kịch bản bao quát tách nguồn, kiểm chứng tín hiệu, đánh giá và báo cáo.
- [x] Đã chọn Spleeter 2-stems cho hai nguồn; BS-RoFormer dùng phần dư, có nguy cơ còn crowd.
- [x] Đã xác định model và cấu hình dự kiến; tải, quyền và tương thích cần xác minh khi tích hợp.
- [x] Có thể chuyển sang lập kế hoạch; kết quả chạy thực tế chưa có và không được giả định.

## Notes

- Chi tiết DSP và tên checkpoint là ràng buộc trực tiếp của đề tài, không phải lựa chọn công nghệ bổ sung ngoài yêu cầu.
- Chưa chạy thí nghiệm, tải trọng số hay kiểm tra giấy phép dữ liệu và checkpoint.
- Spleeter dùng 4.096/1.024; phép kiểm tra DSP ban đầu dùng 2.048/512. Không tự ý áp cấu hình này vào checkpoint.
