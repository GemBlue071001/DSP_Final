# Kịch bản thuyết trình: Cascade tách giọng hát, nhạc nền và tiếng khán giả

Dec 20, 2026 · @trinh tam

Kịch bản nói cho 12 slide của file `slides_main/DSP_Main_cascade.pptx` (nhánh main), khoảng 12 phút.

## Tổng quan

| Slide | Nội dung | Thời lượng |
| --- | --- | --- |
| 1 | Tiêu đề | 0:30 |
| 2 | Bài toán | 1:00 |
| 3 | Phổ STFT | 1:15 |
| 4 | Dây chuyền hai bước | 0:45 |
| 5 | Bước 1: model khán giả | 1:00 |
| 6 | Bước 2: tách giọng, nhạc nền là phần dư | 1:00 |
| 7 | Vì sao bỏ khán giả trước | 1:30 |
| 8 | Cách chạy | 0:45 |
| 9 | Cách chấm điểm | 1:15 |
| 10 | Kết quả | 1:30 |
| 11 | Hạn chế | 0:45 |
| 12 | Kết luận và demo | 1:30 |
|  | **Tổng** | **khoảng 12:45** |

Cách đọc mỗi slide: **Thao tác** là việc làm trên máy (bấm, chỉ chuột, mở file); **Lời nói** là câu nói gần như nguyên văn; **Chuyển ý** là câu nối sang slide sau. Nếu bị giới hạn 10 phút, rút gọn slide 3 và slide 8 trước, giữ nguyên slide 7 và slide 10 vì đó là bằng chứng chính.

Trước khi thuyết trình: điền tên nhóm và giảng viên ở slide 1, mở sẵn 5 file nghe của clip c1 (`mixture`, `vocals_raw` tách thẳng, `vocals_raw` cascade, `instrumental_raw`, `crowd_raw`) và thử loa.

## Slide 1 · Tiêu đề (0:30)

**Thao tác:** đứng giữa, nhìn hội đồng, chưa cần chỉ vào slide.

**Lời nói:**

> Em chào thầy cô và các bạn. Nhóm em xin trình bày đề tài: tách giọng hát, nhạc nền và tiếng khán giả trong bản thu concert. Nói ngắn gọn, đầu vào là một file ghi âm buổi diễn, đầu ra là ba file riêng: giọng ca sĩ, nhạc đệm và tiếng khán giả. Cách làm của nhóm gọi là cascade, nghĩa là làm theo dây chuyền: bỏ tiếng khán giả trước, rồi mới tách giọng.

**Chuyển ý:** “Trước hết, em nói rõ bài toán khó ở chỗ nào.”

## Slide 2 · Bài toán (1:00)

**Thao tác:** chỉ lần lượt ba ô màu bên trái, rồi ô “Bản thu concert”, rồi ba ô bên phải.

**Lời nói:**

> Trong một bản thu concert có ba thứ trộn chung trong một file: giọng ca sĩ, nhạc đệm và tiếng khán giả như vỗ tay, hò reo. Nhóm em muốn đưa file đó vào hệ thống và nhận lại ba file riêng.
>
> Có thể hình dung như một ly sinh tố đã xay: chuối, dâu và sữa đã hòa vào nhau, giờ mình muốn tách lại từng thứ. Kết quả dùng được để làm karaoke, nghe rõ giọng ca sĩ, hoặc làm sạch video live.
>
> Phần khó nhất là tiếng khán giả, vì nó lẫn vào mọi chỗ, trùng tần số với giọng hát, và nghe giống tiếng người.

**Chuyển ý:** “Để máy tính tách được, trước hết nó phải ‘nhìn’ được âm thanh.”

## Slide 3 · Phổ STFT (1:15)

**Thao tác:** chỉ chuột vào hình giọng (trái), lướt theo các đường ngang; sang hình vỗ tay (giữa), lướt theo các vạch dọc; cuối cùng chỉ hình bản trộn (phải).

**Lời nói:**

> Máy tính không nghe được như tai người, nên ta biến âm thanh thành một bức ảnh gọi là phổ, bằng phép biến đổi STFT. Cách làm là chia âm thanh thành những khung rất ngắn, khoảng 46 mili giây, rồi xem mỗi khung có những tần số nào.
>
> Trên ảnh, trục ngang là thời gian, trục dọc là cao độ, chỗ càng sáng là âm càng to.
>
> Giọng hát hiện ra thành các đường kẻ ngang song song, vì ca sĩ giữ một nốt và giọng có nhiều hài. Tiếng vỗ tay thì khác hẳn: là một cơn mưa vạch dọc, vì mỗi tiếng vỗ rất ngắn nên trải ra mọi tần số. Khi trộn lại, như hình bên phải, mưa vạch dọc che gần hết các đường kẻ của giọng. Mô hình AI phải nhìn bức ảnh này để tách ra từng thứ.

**Chuyển ý:** “Vậy nhóm em tách bằng cách nào? Ý tưởng chính rất đơn giản.”

## Slide 4 · Dây chuyền hai bước (0:45)

**Thao tác:** chỉ từ trái sang phải theo mũi tên: Bản trộn → Bước 1 → Bước 2 → Còn lại.

**Lời nói:**

> Nhóm em làm theo dây chuyền hai bước. Bước một, lấy tiếng khán giả ra khỏi bản trộn. Bước hai, từ phần còn lại, lấy giọng hát ra. Những gì còn lại sau cùng chính là nhạc nền.
>
> Giống như vo gạo: nhặt sạn trước rồi mới vo. Từ “cascade” nghĩa là các bước nối tiếp nhau, đầu ra của bước trước là đầu vào của bước sau.

**Chuyển ý:** “Em đi vào từng bước, bắt đầu với bước một.”

## Slide 5 · Bước 1: model khán giả (1:00)

**Thao tác:** chỉ thẻ “Mel-Band RoFormer” bên trái, rồi chỉ hai dòng công thức trong khung tối bên phải.

**Lời nói:**

> Bước một dùng model Mel-Band RoFormer. Đây là một mạng AI đã có người huấn luyện sẵn, nhóm em tải về dùng chứ không train lại. Model này chỉ học đúng một việc: nghe đâu là tiếng đám đông thì nhặt ra. Kết quả được lưu thành file crowd\_raw.wav.
>
> Sau đó, như dòng thứ hai ở khung bên phải, nhóm em lấy bản trộn trừ đi tiếng khán giả, được phần còn lại gồm giọng và nhạc nền. Phép trừ làm trên từng mẫu của sóng âm, nên không mất thông tin: cái gì model không nhận là khán giả thì vẫn ở lại.

**Chuyển ý:** “Phần còn lại này được đưa sang bước hai.”

## Slide 6 · Bước 2: tách giọng, nhạc nền là phần dư (1:00)

**Thao tác:** chỉ thẻ “BS-RoFormer”, rồi khung công thức, rồi dòng phép cộng “Giọng + Nhạc nền + Khán giả = Bản trộn gốc” ở dưới.

**Lời nói:**

> Bước hai dùng BS-RoFormer, một model tách giọng rất mạnh, cũng đã được huấn luyện sẵn. Nó nhận phần còn lại từ bước một và xuất ra giọng hát.
>
> Điểm đặc biệt là nhạc nền không do model nào tạo ra. Nhạc nền chính là phần còn lại trừ đi giọng. Nhờ làm bằng phép trừ, ba file cộng lại đúng bằng bản gốc, như dòng dưới cùng: không mất và không thừa một chút âm thanh nào.

**Chuyển ý:** “Có thể thầy cô sẽ hỏi: sao không đưa thẳng bản trộn vào BS-RoFormer cho nhanh? Slide sau trả lời câu đó.”

## Slide 7 · Vì sao bỏ khán giả trước (1:30)

**Thao tác:** chỉ lần lượt bốn hình phổ: “Giọng đáp án” → “Tách thẳng” (chỉ vào các vệt cong hình vòm ở giữa hình) → “Cascade” → “File khán giả” (chỉ các vệt vòm đã chuyển sang đây). Dừng một nhịp ở hai con số −3,2 dB và 9,2 dB.

**Lời nói:**

> Lý do là model giọng BS-RoFormer chỉ được huấn luyện trên nhạc thu trong phòng thu, chưa từng nghe tiếng đám đông. Mà tiếng hò reo cũng là giọng người, nên model tưởng đó là ca sĩ.
>
> Bốn hình này là phổ của cùng một đoạn nhạc có tiếng hò reo, khán giả to bằng nhạc. Hình trên trái là giọng đáp án. Hình tách thẳng, trên phải, có thêm các vệt cong hình vòm, chính là tiếng hò “wooo” của khán giả bị lẫn vào giọng. Điểm chỉ được âm 3,2 dB.
>
> Với cascade, hình dưới trái, các vệt đó đã biến mất khỏi giọng và chuyển sang file khán giả ở hình dưới phải. Giọng giống đáp án hơn hẳn, đạt 9,2 dB, tức là tăng hơn 12 dB.

**Chuyển ý:** “Hệ thống này chạy thế nào trên thực tế? Em giới thiệu nhanh cách chạy.”

## Slide 8 · Cách chạy (0:45)

**Thao tác:** chỉ dòng lệnh trong khung tối, lướt qua 5 bước tròn, rồi chỉ 4 ô file “Nhận về”.

**Lời nói:**

> Để chạy hệ thống chỉ cần một lệnh PowerShell. Script colab\_run.ps1 sẽ tự thuê một máy có card đồ họa của Google Colab, upload code và file nhạc, tải hai model về, chạy tách, tải kết quả về máy, rồi tự trả máy, kể cả khi có lỗi, để không tốn tiền.
>
> Kết quả là ba file âm thanh và một file metadata ghi lại thiết bị, thời gian chạy và model đã dùng. Máy cá nhân của em không cần card đồ họa mạnh.

**Chuyển ý:** “Có kết quả rồi, làm sao biết tách tốt hay dở?”

## Slide 9 · Cách chấm điểm (1:15)

**Thao tác:** chỉ dải 4 ô quy trình ở trên, rồi ba con số +5 / 0 / −5 dB, cuối cùng chỉ thẻ “Điểm SI-SDR”.

**Lời nói:**

> Concert thật không có bản gốc từng phần để so sánh. Nên nhóm em tự pha “ly sinh tố”: lấy các bài hát trong bộ dữ liệu MUSDB18 vốn có sẵn từng phần riêng, thêm tiếng vang 80 mili giây như trong hội trường, rồi thêm tiếng khán giả. Tự pha thì biết công thức, nên chấm được máy tách đúng bao nhiêu.
>
> Tiếng khán giả được trộn ở ba mức: +5 dB là khán giả nhỏ hơn nhạc, 0 dB là bằng nhạc, và −5 dB là khán giả to hơn nhạc.
>
> Điểm dùng là SI-SDR, đo kết quả giống đáp án tới đâu, tính bằng dB, càng cao càng tốt. Cứ tăng 10 dB nghĩa là lỗi nhỏ đi 10 lần. Nhóm em thử trên 6 bài khác nhau, mỗi bài 7 giây, xen kẽ tiếng vỗ tay và tiếng hò reo.

**Chuyển ý:** “Và đây là kết quả.”

## Slide 10 · Kết quả (1:30)

**Thao tác:** nói rõ màu trước: cột xám là tách thẳng, cột xanh là cascade. Chỉ biểu đồ nhạc nền (phải) trước, rồi biểu đồ giọng (trái), chỉ vào cột “Hò reo 0” và “Hò reo −5”. Kết thúc ở hai con số lớn bên dưới.

**Lời nói:**

> Đây là kết quả trên 6 bài. Cột xám là tách thẳng bằng BS-RoFormer, cột xanh là cascade.
>
> Em xin bắt đầu với biểu đồ bên phải, nhạc nền. Cột xanh cao hơn cột xám ở cả 6 bài. Trung bình nhạc nền tăng từ 1,3 lên 12 dB, tức là lỗi nhỏ đi hơn 10 lần. Lý do là khi tách thẳng, toàn bộ tiếng khán giả nằm lại trong nhạc nền, còn cascade đã lấy ra trước.
>
> Biểu đồ bên trái là giọng hát. Trung bình tăng từ 3,1 lên 7,5 dB. Tăng mạnh nhất là hai bài có tiếng hò reo: từ âm 3,2 lên 9,2, và từ âm 12,7 lên 1,3 dB. Đúng như slide 7: không bỏ khán giả trước thì model giọng nhận nhầm tiếng hò reo là ca sĩ.

**Chuyển ý:** “Tuy vậy, thầy cô có thể thấy hai bài mà cột xanh của giọng thấp hơn. Em nói về điều đó ở phần hạn chế.”

## Slide 11 · Hạn chế (0:45)

**Thao tác:** chỉ lần lượt 4 thẻ theo thứ tự trái trên, phải trên, trái dưới, phải dưới.

**Lời nói:**

> Cascade vẫn có bốn hạn chế. Thứ nhất, với tiếng vỗ tay, model khán giả đôi khi lấy nhầm một chút giọng, nên ở hai bài giọng giảm nhẹ, chưa tới 2 dB. Thứ hai, chạy hai model nối tiếp nên chậm gần gấp đôi: khoảng 4,2 giây cho 7 giây nhạc, so với 2,3 giây khi tách thẳng. Thứ ba, nhóm mới thử trên 6 đoạn ngắn, còn concert thật thì chỉ đánh giá được bằng tai. Cuối cùng, nhóm chưa xác minh giấy phép của hai checkpoint, nên không đăng lại chúng.

**Chuyển ý:** “Em xin tóm lại và mời thầy cô nghe thử.”

## Slide 12 · Kết luận và demo (1:30)

**Thao tác:** đọc ba ý kết luận, chỉ vào số thứ tự. Sau đó mở lần lượt 5 file của clip c1, mỗi file nghe khoảng 5 giây, nói một câu ngắn trước mỗi file.

**Lời nói:**

> Tóm lại có ba ý. Một, bỏ khán giả trước rồi mới tách giúp cả ba nguồn sạch hơn, nhạc nền tốt lên khoảng 11 dB. Hai, model giọng không còn nhầm tiếng hò reo là ca sĩ. Ba, hệ thống chạy bằng một lệnh, không cần máy mạnh, và ba file cộng lại đúng bằng bản gốc.
>
> Bây giờ em xin mở demo đoạn có tiếng hò reo.

Lời dẫn trước mỗi file nghe:

1. `mixture`: “Đây là bản trộn, thầy cô để ý tiếng hò reo lẫn với giọng.”
2. `vocals_raw` (tách thẳng): “Đây là giọng khi tách thẳng, vẫn còn tiếng hò reo.”
3. `vocals_raw` (cascade): “Còn đây là giọng qua cascade, tiếng hò reo gần như mất.”
4. `instrumental_raw`: “Nhạc nền sau cascade.”
5. `crowd_raw`: “Và đây là tiếng khán giả được tách riêng.”

> Em xin cảm ơn thầy cô và các bạn đã lắng nghe. Nhóm em sẵn sàng nhận câu hỏi.

## Câu hỏi có thể gặp

**Sao nhóm không tự train model?**\
Train một model tách nguồn tốt cần nhiều dữ liệu và nhiều giờ GPU. Hai checkpoint có sẵn đã được huấn luyện kỹ, nên nhóm tập trung vào cách ghép chúng và đo kết quả.

**Phần xử lý tín hiệu số nằm ở đâu?**\
Ở STFT và iSTFT (chia khung, cửa sổ Hann, FFT), mask trên miền thời gian–tần số, phép trừ trên dạng sóng, đổi tần số lấy mẫu về 44,1 kHz, trộn tiếng khán giả theo SNR và đo SI-SDR.

**Sao dùng SI-SDR mà không so trực tiếp sóng âm?**\
SI-SDR bỏ qua chuyện to hay nhỏ hơn đáp án, chỉ đo hình dạng tín hiệu đúng tới đâu. Một bản tách đúng nhưng nhỏ hơn một chút vẫn được điểm cao.

**Với tiếng vỗ tay, sao giọng lại giảm?**\
Model khán giả đôi khi lấy nhầm một phần giọng vào file khán giả, nên phần đó mất khỏi file giọng. Ở hai bài vỗ tay, giọng giảm 0,5 dB và 1,9 dB.

**Concert thật thì sao?**\
Concert thật không có đáp án nên chưa có điểm; nhóm chỉ nghe và ghi lại lỗi. Đây là hạn chế đã nêu ở slide 11.

**Nhóm có thử cách nào khác không?**\
Có, ở nhánh `legacy/direct-pipelines`: spectral gate sau khi tách thay đổi chưa tới 0,3 dB; lọc trước bằng Wiener hoặc NMF với mẫu khán giả nâng nhạc nền 7–9 dB nhưng làm hỏng giọng. Cascade nâng được cả hai mà không cần mẫu khán giả.
