# Thêm khách hàng hay chỉ thêm bản sao? Kiểm định đóng băng trên tập sản phẩm giữ lại về người trả lời tổng hợp do LLM tạo ra để ước lượng ý định mua với mẫu nhỏ

*Bản dịch tiếng Việt để đọc tham khảo. Bản tiếng Anh là bản gốc; nếu hai bản khác nhau, bản tiếng Anh được ưu tiên. Thuật ngữ kỹ thuật và tên biến (combo, shrink_k, H1, H2a, H2b, H3, d̄, ȳ, θ̂, Δ × 1000, w, k, λ, n) được giữ nguyên.*

Truong Manh Nguyen · Học viên thạc sĩ, Đại học Pisa · Bản thảo ngày 21 tháng 12 năm 2026

*Tác giả quyết định câu hỏi nghiên cứu và thiết kế, chỉ đạo nghiên cứu và chuẩn bị bài viết này với sự hỗ trợ của AI. Dưới sự chỉ đạo của tác giả, các công cụ AI tạo sinh đã viết mã, chạy phân tích và soạn bản thảo. Một mô hình ngôn ngữ, Qwen3-8B, sinh ra các câu trả lời tổng hợp mà nghiên cứu đánh giá. Chi tiết nằm ở mục "Sử dụng công cụ AI" trong phần Tuyên bố.*

## Tóm tắt
Một doanh nghiệp nhỏ thử nghiệm sản phẩm mới có thể chỉ khảo sát được vài khách hàng tiềm năng. Mô hình ngôn ngữ lớn (LLM) có thể tạo ra "người trả lời tổng hợp", nhưng câu trả lời của họ có giúp ước lượng ý định mua chính xác hơn không? Các nghiên cứu trước thường so sánh ước lượng như vậy với trung bình mẫu thô. Mốc so sánh đó dễ vượt: khi mẫu rất nhỏ, chỉ cần kéo ước lượng về một giá trị trung tâm hợp lý là sai số thường đã giảm, kể cả khi giá trị đó không nói gì về sản phẩm. Chúng tôi so sánh ước lượng có dùng LLM với một phép điều chỉnh thống kê không dùng LLM, được tinh chỉnh ngang bằng.

Chúng tôi dùng câu hỏi về ý định mua của 20 sản phẩm trong panel Twin-2K-500. Mọi thiết lập được chọn trên 10 sản phẩm phát triển rồi kiểm định một lần trên 10 sản phẩm giữ lại, với 3 đến 50 người trả lời thật mỗi sản phẩm. Tính trung bình trên mười sản phẩm giữ lại, phép điều chỉnh đơn giản chính xác hơn mọi ước lượng có dùng LLM, ở mọi phép thử đạt kiểm tra chất lượng (5 đến 20 người trả lời). Với năm người trả lời, sai số điển hình của phép điều chỉnh này là 13 điểm phần trăm, so với 19 điểm khi kéo ước lượng về câu trả lời của LLM và 21 điểm của trung bình mẫu thô. Người trả lời tổng hợp do Qwen3-8B sinh ra có tỷ lệ mua cao hơn người thật 36 đến 38 điểm phần trăm và chỉ xếp hạng sản phẩm ở mức trung bình. Phần lớn lợi ích bề ngoài so với trung bình mẫu đến từ chính phép điều chỉnh, không phải từ LLM. Một mô hình học máy dùng nhân khẩu học và giá thông thường, không dùng LLM, cũng không tốt hơn một mốc đơn giản. Các tuyên bố về người trả lời tổng hợp nên được kiểm định so với mốc thống kê tinh chỉnh ngang bằng, trên những sản phẩm không dùng để tinh chỉnh.

**Từ khóa:** người trả lời tổng hợp; mô hình ngôn ngữ lớn; ý định mua; ước lượng co; mẫu nhỏ; bản sao số (digital twins)

## 1. Giới thiệu
Một doanh nghiệp nhỏ thử nghiệm sản phẩm mới có thể chỉ có vài câu trả lời khảo sát. Nhiều doanh nghiệp nhỏ và vừa (SME) gặp rào cản do quy mô khi tìm kiếm kỹ năng, tài chính và kiến thức (OECD, 2019). Trong một khảo sát qua thư, các SME ở Úc rất ít khi thu thập thông tin thị trường một cách chính thức, hiếm khi thuê tư vấn bên ngoài và chủ yếu dựa vào tiếp xúc với khách hàng (Venkatesan & Soutar, 2001). Cả hai nguồn đều không cho biết các doanh nghiệp này phỏng vấn bao nhiêu người. Khoảng 3 đến 50 người trả lời mỗi sản phẩm trong nghiên cứu này là giả định của chính chúng tôi về mức mà một doanh nghiệp không có ngân sách nghiên cứu có thể làm được.

Ước lượng từ ít câu trả lời như vậy rất nhiễu. Với năm người trả lời và tỷ lệ mua thật là 50%, tỷ lệ mẫu có sai số chuẩn khoảng 22 điểm phần trăm. Trong hơn một phần ba số mẫu như vậy, tỷ lệ mẫu sẽ từ 20% trở xuống hoặc từ 80% trở lên. Một giải pháp được đề xuất là dùng LLM tạo ra khách hàng nhân tạo, hỏi họ cùng câu hỏi và gộp câu trả lời của họ với câu trả lời của người thật. Ngày càng nhiều nhà cung cấp và nhà nghiên cứu đưa các "mẫu silicon" này vào nghiên cứu thị trường (Sarstedt et al., 2024; Brand et al., 2023).

Một doanh nghiệp có 5 đến 20 người trả lời nên trả tiền cho LLM, hay chỉ cần một phép điều chỉnh thống kê đơn giản, miễn phí, là đủ? Câu trả lời phụ thuộc vào việc so với cái gì. Phần lớn nghiên cứu đến nay dùng tương quan, tỷ lệ trùng khớp hay độ giống nhau giữa các phân phối câu trả lời để đánh giá đầu ra của LLM giống câu trả lời của người đến mức nào (Argyle et al., 2023; Maier et al., 2025; Toubia et al., 2025). Các nghiên cứu kết hợp dự đoán của LLM với dữ liệu thật thường báo cáo cải thiện so với bộ ước lượng cổ điển chỉ dùng dữ liệu người (Broska et al., 2025; Krsteski et al., 2026). Cả hai kiểu so sánh này đều không cho biết liệu một bộ ước lượng thống kê không dùng LLM có làm tốt ngang như vậy hay không. Khi n rất nhỏ, co trung bình mẫu về một giá trị trung tâm hợp lý thường giảm sai số, kể cả khi giá trị đó không chứa thông tin gì về sản phẩm. Do đó, một phép so sánh công bằng cần một bộ ước lượng thống kê không dùng LLM, dùng cùng dữ liệu, được tinh chỉnh như nhau và được đánh giá theo cùng quy tắc quyết định. Số ít nghiên cứu mà chúng tôi biết có dùng bộ ước lượng như vậy đều có tổng mẫu từ 50 người trở lên và không xem xét ý định mua trên các sản phẩm giữ lại.

Hai preprint gần đây có dùng kiểu baseline này. Kim (2026) so sánh có đăng ký trước (preregistered) mười bộ ước lượng tỷ lệ sử dụng nhị phân trên một panel truyền thông Hàn Quốc, với tổng ngân sách hiệu chỉnh từ 50 đến 800 người trả lời, chia cho 14 phân khúc nhân khẩu học. Trong số các bộ ước lượng chỉ dùng dữ liệu hiệu chỉnh, hồi quy đa cấp là chính xác nhất. Theo quy tắc quyết định của nghiên cứu, không phép so sánh đăng ký trước nào chứng minh được panel tổng hợp có lợi thế so với hồi quy này. Với các phân khúc có quan sát, dùng panel tổng hợp làm prior cố định tốt hơn ước lượng trực tiếp ở mọi mức ngân sách nhưng kém chính xác hơn hồi quy đa cấp. Với các phân khúc không có quan sát, prior cố định chỉ trả về đúng tỷ lệ tổng hợp thô, nên sai số không giảm khi ngân sách tăng. Trong một phân tích khám phá, đưa chính panel đó vào hồi quy đa cấp làm biến hiệp phương (covariate) đã giảm sai số ở các phân khúc này. Mức giảm xuất hiện ở mọi mức ngân sách với một LLM và chỉ ở hai mức nhỏ nhất với LLM còn lại.

Rennard và Xypolopoulos (2026) ước lượng ý kiến của các nhóm con từ 100 người trả lời mỗi câu hỏi, trung vị năm người mỗi nhóm con. Khi không được cho kết quả khảo sát nào, mọi LLM họ thử đều kém chính xác hơn một quy tắc gán kết quả chung của mẫu cho mọi nhóm con. Họ cũng cho LLM xem kết quả chung đó rồi lấy trung bình có trọng số giữa ước lượng của nó và một hồi quy đa cấp khớp trên cùng những người trả lời; chúng tôi gọi bộ ước lượng này là bộ ước lượng lai có neo (anchored hybrid). Với mô hình chính, nó giảm sai số bình phương 25 đến 31% so với chỉ dùng hồi quy. Mức cải thiện với bốn mô hình khác nhỏ hơn.

Ở cả hai nghiên cứu, các bộ ước lượng tốt hơn hồi quy đa cấp đều dùng dữ liệu thật để xác định mức của biến kết quả, tức là tỷ lệ nhìn chung cao hay thấp. Các bộ ước lượng đó còn khác phần còn lại ở những điểm khác, nên không nghiên cứu nào tách riêng được tác động của lựa chọn này. Cả hai nghiên cứu khác với chúng tôi về đại lượng mục tiêu, thông tin điều kiện và kiến trúc bộ ước lượng. Không nghiên cứu nào xem xét ý định mua ở cấp sản phẩm với mọi trọng số được đóng băng để đánh giá trên các sản phẩm giữ lại.

Nghiên cứu thứ ba, Reusens et al. (2026), dùng chính phần định giá của Twin-2K-500 để thay người trả lời thật bằng các tác tử LLM. Các tác tử cho tỷ lệ mua cao hơn và vi phạm nhiều hơn quy luật cầu dốc xuống. Nghiên cứu đó so sánh đường cầu chứ không so sánh các bộ ước lượng.

Câu hỏi nghiên cứu của chúng tôi là: **với cùng n người trả lời thật, việc thêm người trả lời tổng hợp từ LLM có giảm sai số ước lượng tỷ lệ mua của một sản phẩm nhiều hơn phép co thống kê được tinh chỉnh ngang bằng hay không?**

Chúng tôi kiểm định bốn giả thuyết trên các sản phẩm giữ lại của panel Twin-2K-500 (Toubia et al., 2025), với n từ 3 đến 50. H1, giả thuyết chính, so sánh co về tỷ lệ mua tổng hợp của LLM với co về 0.5. H2a điều chỉnh độ lệch trung bình của LLM trên các sản phẩm phát triển. H2b áp dụng một phép hiệu chỉnh lấy cảm hứng từ suy luận có dự đoán hỗ trợ (PPI; Angelopoulos et al., 2023). H3 hỏi liệu một prior học máy dựa trên nhân khẩu học và giá thông thường, không dùng LLM, có tốt hơn một prior đơn giản tính từ các sản phẩm phát triển ("dev prior") hay không. Chúng tôi tinh chỉnh mọi trọng số trên 10 sản phẩm phát triển, đóng băng chúng rồi phân tích 10 sản phẩm kiểm định (test) đúng một lần.

Ở mọi ô hợp lệ về kỹ thuật (n = 5, 10 và 20), mọi nhánh LLM đều kém chính xác hơn phép co về 0.5 có tinh chỉnh. Tại n = 5, căn sai số bình phương trung bình là 13 điểm phần trăm với phép co có tinh chỉnh, 19 với phép co về LLM và 21 với trung bình mẫu thô. Như vậy, co về LLM có tốt hơn trung bình mẫu thô, nhưng một hằng số 0.5 với cùng trọng số cho kết quả tốt hơn nó tại n = 5 và không phân biệt được với nó tại n = 10 và 20. Trong các ô hợp lệ, người trả lời tổng hợp phóng đại ý định mua 36 đến 38 điểm phần trăm và xếp hạng sản phẩm chỉ ở mức trung bình. Chúng tôi báo cáo riêng các ô LLM tại n = 3 và 50 vì chúng không đạt giới hạn hợp lệ. Prior học máy (XGBoost) cũng không tốt hơn dev prior.

Chúng tôi xem nghiên cứu này là một lần lặp lại và mở rộng các nghiên cứu gần đây. Ba đóng góp của nó liên quan đến việc chọn mốc so sánh thống kê, cách diễn giải dự báo của LLM và việc ghi lại quy trình nghiên cứu. Thứ nhất, chúng tôi so sánh người trả lời tổng hợp với phép co được tinh chỉnh ngang bằng cho ý định mua nhị phân, với 3 đến 50 câu trả lời mỗi sản phẩm (các so sánh LLM hợp lệ về kỹ thuật ở 5 đến 20). Không nghiên cứu nào ở trên kết hợp mẫu nhỏ như vậy với việc giữ lại ở cấp sản phẩm và trọng số đóng băng. Thứ hai, chúng tôi xem xét độ lệch mức (level bias) của dự báo LLM và khả năng xếp hạng sản phẩm của chúng. Các chẩn đoán này đưa ra một giải thích hợp lý cho việc hiệu chỉnh dự báo trên các sản phẩm phát triển chỉ thu hẹp chứ không xóa được khoảng cách. Thứ ba, chúng tôi ghi lại một quy trình dùng mô hình trọng số mở cố định theo commit, một phép chia dữ liệu được băm (hash), đầu ra của mô hình được lưu lại và các cơ chế bảo vệ chống truy cập sớm vào kết quả, đồng thời báo cáo các điểm lệch so với kế hoạch ban đầu. Mục 6.6 đặt kết quả của chúng tôi bên cạnh các nghiên cứu trước.

## 2. Các nghiên cứu liên quan
**Người trả lời tổng hợp và cách đánh giá.** Argyle et al. (2023) cho thấy GPT-3, khi được cho tiểu sử khảo sát, tái tạo được các mẫu hình lựa chọn bỏ phiếu. Các nghiên cứu sau phát hiện câu trả lời tổng hợp ít biến thiên hơn câu trả lời của người và cho hệ số hồi quy thường khác với hệ số ước lượng trên khảo sát thật (Bisbee et al., 2024). Wang et al. (2025) phát hiện LLM làm phẳng sự khác biệt bên trong các nhóm bản sắc.

Twin-2K-500 được công bố để giúp các nhà nghiên cứu xây dựng và đánh giá bản sao số của 2,058 người từ câu trả lời của họ cho hơn 500 câu hỏi (Toubia et al., 2025). Reusens et al. (2026) thay toàn bộ người trả lời thật trong phần định giá bằng các tác tử LLM. Các tác tử cho tỷ lệ mua cao hơn người thật và vi phạm nhiều hơn quy luật cầu dốc xuống. Trên 19 nghiên cứu có đăng ký trước với cùng nhóm người tham gia, các bản sao số tương quan yếu với người thật tương ứng (r trung bình = 0.20). Các phân tích bổ sung, không đăng ký trước, chỉ ra các biến dạng hệ thống như rập khuôn và siêu duy lý (Peng et al., 2026).

Về ý định mua, Maier et al. (2025) tái tạo phân phối thang Likert bằng ánh xạ tương đồng ngữ nghĩa. Gui và Toubia (2023) cho thấy mô phỏng cầu bằng LLM cho 40 sản phẩm ở các mức giá ngẫu nhiên có thể bị nhiễu (confounded) khi đối tượng được mô phỏng không biết thiết kế thí nghiệm. Phần lớn các nghiên cứu này đánh giá câu trả lời tổng hợp giống dữ liệu người đến mức nào. Chúng chưa cho biết các ước lượng thu được sẽ chính xác đến đâu.

**Kết hợp dự đoán của LLM với dữ liệu người.** Suy luận có dự đoán hỗ trợ kết hợp một tập dữ liệu nhỏ có nhãn với nhiều dự đoán của mô hình trên các đơn vị không có nhãn. Phương pháp dùng phần dư từ dữ liệu có nhãn để hiệu chỉnh độ lệch của dự đoán (Angelopoulos et al., 2023). Thiết kế "mixed subjects" áp dụng cách tiếp cận này cho dự đoán của LLM về câu trả lời của người (Broska et al., 2025).

Krsteski et al. (2026) phát hiện tổng hợp LLM thô gây ra độ lệch 24 đến 86% trong ước lượng khảo sát. Hiệu chỉnh bằng câu trả lời của người giảm độ lệch xuống dưới 5% và tăng cỡ mẫu hiệu dụng tối đa 14%. Ye và Yoganarasimhan (2026) nghiên cứu cách phân bổ người trả lời thật giữa các câu hỏi khi độ tin cậy của LLM khác nhau. Wang et al. (2026) đề xuất một bộ ước lượng tăng cường dữ liệu, kết hợp dữ liệu do LLM sinh ra với dữ liệu thật, cho phân tích conjoint. Li và Ignatiadis (2025) kết hợp PPI với phép co Bayes thực nghiệm trên nhiều trung bình song song. Các phương pháp này giả định có các đơn vị thật không có nhãn hoặc nhiều nhiệm vụ. Đối chứng thông thường của chúng là bộ ước lượng chỉ dùng dữ liệu người.

**Baseline thống kê công bằng.** Phép co có lịch sử lâu dài trong ước lượng tỷ lệ với mẫu nhỏ (ví dụ Efron & Morris, 1975). Kim (2026) và Rennard và Xypolopoulos (2026) so sánh ước lượng khảo sát có bổ sung LLM với các bộ ước lượng thống kê đã tinh chỉnh, trong điều kiện đăng ký trước hoặc tinh chỉnh đóng băng. Kết quả của hai nghiên cứu cùng gợi ý rằng điều quan trọng là LLM cung cấp phần nào của ước lượng. Khi LLM cung cấp mức của biến kết quả, ước lượng kém chính xác hơn baseline thống kê. Prior tổng hợp cố định của Kim kém chính xác hơn hồi quy đa cấp. Khi không có kết quả khảo sát, các mô hình của Rennard và Xypolopoulos kém chính xác hơn kết quả chung của mẫu. Khi dữ liệu thật cung cấp mức, thông tin tổng hợp đã cải thiện ước lượng, cả ở dạng biến hiệp phương trong phân tích khám phá của Kim lẫn ở vai trò một thành phần trong bộ ước lượng lai có neo của Rennard và Xypolopoulos. Các bộ ước lượng đó còn khác ở những điểm khác, nên không nghiên cứu nào tách riêng được vai trò của mức. Nghiên cứu của chúng tôi mở rộng phép so sánh sang ý định mua ước lượng từ mẫu rất nhỏ cho mỗi sản phẩm. H1 lấy mức từ mô hình, H2a hiệu chỉnh mức đó bằng các sản phẩm khác, còn H2b cộng vào trung bình mẫu một phần hiệu chỉnh dựa trên LLM.

**Định vị.** Nghiên cứu của chúng tôi khác các tài liệu trên ở bốn điểm có thể kiểm chứng: (i) tổng cộng 3 đến 50 người trả lời mỗi sản phẩm; (ii) ý định mua nhị phân ở mức giá ngẫu nhiên; (iii) các sản phẩm giữ lại, tách biệt với những sản phẩm phát triển đã dùng để tinh chỉnh và đóng băng mọi trọng số; và (iv) một prior học máy không dùng LLM. Prior này dùng nhân khẩu học và giá thông thường. Đối chứng của nó, dev prior, là tỷ lệ mua trung bình của các sản phẩm phát triển, tính từ cùng người và cùng sản phẩm nhưng không có các biến dự báo đó. Chúng tôi không kiểm định hai cách tiếp cận đã cải thiện ước lượng trong hai nghiên cứu trên, là mô hình biến hiệp phương mang tính khám phá của Kim và bộ ước lượng lai có neo của Rennard và Xypolopoulos.

## 3. Dữ liệu
### 3.1 Người trả lời, sản phẩm và đại lượng cần ước lượng
Chúng tôi dùng Twin-2K-500 (Toubia et al., 2025) ở phiên bản Hugging Face cố định f883165a. Panel gồm 2,058 người tham gia ở Mỹ đã hoàn thành bốn đợt khảo sát. Trong phần định giá của đợt 4, mỗi người cho biết họ có mua từng sản phẩm trong 40 sản phẩm tạp hóa và gia dụng hay không (Có/Không). Giá hiển thị của mỗi sản phẩm được rút từ một lưới 11 mức, từ 0% đến 200% giá thông thường, bước 20% (Toubia et al., 2025, Phụ lục A.8; giá thông thường ở Bảng A4). Thứ tự hiển thị được ngẫu nhiên hóa cho từng người.

Câu hỏi thứ k có thể ứng với các sản phẩm khác nhau ở những người khác nhau. Vì vậy, chúng tôi ghép mỗi câu trả lời với một sản phẩm theo tên sản phẩm trong câu hỏi đã hiển thị cho người đó. Chúng tôi chỉ giữ người tham gia nếu cả 40 vị trí hiển thị ánh xạ tới 40 sản phẩm khác nhau. Cả 2,058 người đều thỏa điều kiện này, nên quy tắc không loại ai. Trước khi dùng bất kỳ kết quả nào, chúng tôi kiểm tra phép liên kết này trên người và sản phẩm phát triển. Nhãn câu trả lời hiển thị khớp với mã câu trả lời sạch ở 6,790 trên 6,790 câu trả lời.

Đại lượng cần ước lượng (E1) là θ_j, tỷ lệ dân số mục tiêu trả lời Có với sản phẩm j, lấy trung bình trên phép gán giá ngẫu nhiên. Vì vậy, nó mô tả ý định mua trên toàn bộ dải giá, từ miễn phí đến gấp đôi giá thông thường. Nó không đo nhu cầu tại một mức giá bán dự kiến. Dưới phép gán ngẫu nhiên, trung bình mẫu của n câu trả lời thật rút từ cùng dân số là ước lượng không chệch của θ_j, kể cả khi không biết giá hiển thị cho từng người.

Một đại lượng theo giá (θ tại một mức giá) cần biết giá hiển thị cho từng người. Bộ dữ liệu có hai trường giá ứng viên. Với những người có bản ghi đầy đủ, cả hai trường đều khớp với thứ tự sản phẩm và với gần như mọi mức giá trong văn bản câu hỏi được công bố. Dù vậy, chúng tôi vẫn không xác nhận được giá đã hiển thị. Một trường giống hệt nhau ở đợt 3 và đợt 4 với cả 2,058 người. Trường kia bị thiếu hoặc mâu thuẫn ở 143 trên 82,320 ô. Chúng tôi không tìm thấy tài liệu nào cho biết người tham gia đã thấy mức giá nào ở đợt 4. Vì vậy, chúng tôi đã tắt đại lượng theo giá trước mọi phân tích và không báo cáo nó.

### 3.2 Phân chia dữ liệu
Chúng tôi dùng hàm băm có muối (salted hash) của mã người tham gia để chia họ vào bốn vai trò rời nhau. Nhóm khung phát triển (development frame group) có 297 người và nhóm chuẩn phát triển (development truth group) có 382 người. Nhóm khung kiểm định có 501 người và nhóm chuẩn kiểm định có 878 người. Tổng các con số này bằng toàn bộ 2,058 người. Mọi người đều có câu trả lời hợp lệ cho mọi sản phẩm và hồ sơ nhân khẩu học đầy đủ, nên quy tắc chỉ giữ ca đầy đủ không loại ai. Nhóm khung và nhóm chuẩn là các tập con ngẫu nhiên rời nhau của cùng một panel.

Chúng tôi chỉ rút mẫu nhỏ từ nhóm khung. Với mỗi sản phẩm, mốc chuẩn θ̂_j là tỷ lệ trả lời Có trong nhóm chuẩn tương ứng. Chúng tôi gọi tắt nó là tỷ lệ thật, dù bản thân nó cũng là một ước lượng của θ_j. Trên các sản phẩm phát triển, chênh lệch căn trung bình bình phương giữa tỷ lệ của nhóm khung và nhóm chuẩn là 2.8 điểm phần trăm, lớn nhất 5.4 điểm. Chênh lệch này giới hạn độ chính xác khi chấm điểm bất kỳ bộ ước lượng nào và quan trọng nhất tại n = 50. Chênh lệch căn trung bình bình phương này không lớn hơn mức mà riêng việc lấy mẫu sẽ gây ra với hai nhóm 297 và 382 người (khoảng 3.6 điểm).

Nhóm chuẩn kiểm định lớn hơn (878 người), cho phương sai lấy mẫu khoảng 0.224/878 ≈ 0.00026 mỗi sản phẩm. Vì nhóm khung và nhóm chuẩn gồm những người khác nhau, phương sai này cộng thêm cùng một lượng vào sai số kỳ vọng của mọi nhánh. Theo kỳ vọng, nó triệt tiêu trong các hiệu số ghép cặp, nhưng nó đặt ra một cận dưới cho sai số bình phương trung bình kỳ vọng trong Bảng 5. Tại n = 50, nó chiếm khoảng 6% sai số của trung bình mẫu.

Chúng tôi sàng lọc tính đủ điều kiện của sản phẩm chỉ dựa trên số lượng câu trả lời, không xem câu trả lời Có/Không. Sau đó, chúng tôi sắp xếp các sản phẩm đủ điều kiện theo một hàm băm có muối, lấy mười sản phẩm đầu làm sản phẩm phát triển và mười sản phẩm tiếp theo làm sản phẩm kiểm định (Bảng 1). Giá trị muối và mã nằm trong kho mã. Chúng tôi không bao giờ dùng 20 sản phẩm còn lại. Chúng tôi băm tệp phân chia và không bao giờ ghi lại nó. Mã chặn mọi truy cập vào kết quả kiểm định cho đến khi có bản ghi mở khóa (Mục 4.6).

**Bảng 1. Sản phẩm và tỷ lệ mua thật**

| Giai đoạn | Dòng Bảng A4 | Sản phẩm (rút gọn) | Giá thông thường (USD) | Tỷ lệ thật |
| ----- | ----- | ----- | ----- | ----- |
| Phát triển | 35 | Arm & Hammer baking soda, 1 lb | 1.54 | 0.830 |
| Phát triển | 17 | Smart Ones ziti frozen meal | 2.26 | 0.589 |
| Phát triển | 26 | Chobani non-fat Greek yogurt, 32 oz | 5.58 | 0.466 |
| Phát triển | 20 | Pop-Ice fruit freezer pops, 80 ct | 6.17 | 0.419 |
| Phát triển | 21 | Oscar Mayer chopped ham, 16 oz | 4.33 | 0.408 |
| Phát triển | 11 | Folgers ground coffee, 40.3 oz | 13.24 | 0.372 |
| Phát triển | 15 | Haribo Goldbears, 28.8 oz | 6.48 | 0.335 |
| Phát triển | 6 | Purina Dog Chow, 44 lb | 29.17 | 0.319 |
| Phát triển | 16 | Coca-Cola Zero Sugar, 6 pack | 5.18 | 0.304 |
| Phát triển | 3 | Horizon organic milk boxes, 12 pack | 13.98 | 0.241 |
| Kiểm định | 30 | Eggland's Best eggs, 12 XL | 3.18 | 0.827 |
| Kiểm định | 34 | Purex liquid detergent, 128 oz | 9.97 | 0.654 |
| Kiểm định | 25 | Land O Lakes salted butter, 16 oz | 5.28 | 0.531 |
| Kiểm định | 24 | John Soules chicken fajita strips | 5.98 | 0.503 |
| Kiểm định | 39 | Tylenol Extra Strength, 100 ct | 10.97 | 0.499 |
| Kiểm định | 22 | Oscar Mayer beef franks, 10 ct | 3.94 | 0.495 |
| Kiểm định | 23 | Oscar Mayer cooked bacon, 2.52 oz | 4.27 | 0.443 |
| Kiểm định | 8 | Doritos Nacho Cheese, party size | 5.94 | 0.417 |
| Kiểm định | 1 | Capri Sun variety pack, 30 ct | 9.43 | 0.353 |
| Kiểm định | 33 | Bud Light, 24 pack | 20.98 | 0.189 |

*Ghi chú.* Tỷ lệ thật là mốc chuẩn θ̂_j: tỷ lệ trả lời Có trong nhóm chuẩn (382 người ở giai đoạn phát triển, 878 người ở giai đoạn kiểm định), lấy trung bình trên các mức giá ngẫu nhiên.

## 4. Thiết kế và kế hoạch phân tích
### 4.1 Thiết kế lấy mẫu lặp
Với mỗi n ∈ {3, 5, 10, 20, 50} và mỗi lần lặp trong 30 lần lặp, chúng tôi rút một mẫu S gồm n người từ nhóm khung. Người đủ điều kiện có hồ sơ đầy đủ và có câu trả lời cho mọi sản phẩm trong tập. Chúng tôi dùng cùng một S cho mọi phương pháp và mọi sản phẩm, nên mọi so sánh đều là so sánh ghép cặp. Các lần lặp có thể chung người tham gia, và các sản phẩm dùng chung mẫu. Phân tích bất định lấy mẫu lại nguyên từng lần lặp để giữ sự phụ thuộc giữa các sản phẩm trong cùng một lần lặp. Nó coi các lần lặp là các lần rút có thể hoán đổi và không bao giờ coi hồ sơ tổng hợp là quan sát độc lập.

### 4.2 Người trả lời tổng hợp
Chúng tôi dùng Qwen3-8B (Yang et al., 2025) ở commit b968826d, chạy bằng vLLM 0.35.0 (Kwon et al., 2023). Mô hình chạy ở độ chính xác bf16, tắt chế độ suy luận (reasoning), nhiệt độ 1.0, top-p 0.95 và không cắt top-k. Quá trình sinh gồm hai giai đoạn.

*Giai đoạn hồ sơ.* Với mỗi mẫu S, chúng tôi đưa cho mô hình giá trị của n người thật ở 14 biến nhân khẩu học thuộc đợt 1, chỉ dùng nhãn đã giải mã. Lời nhắc (prompt) gồm các giá trị được phép của từng biến và một chỉ dẫn cố định: mô tả một người mới, khác đi. Mô hình không nhận câu trả lời mua, giá, các câu hỏi định giá khác của đợt 1 đến đợt 3, văn bản persona hay thông tin từ các mẫu khác. Chúng tôi giới hạn đầu vào ở nhân khẩu học để giảm nguy cơ các câu trả lời khảo sát khác gián tiếp làm lộ câu trả lời mua. Vì vậy, mô hình không dùng được lịch sử cá nhân phong phú hơn trong Twin-2K-500 (Mục 6.5).

Chúng tôi gửi cùng một lời nhắc K = 100 lần với các seed khác nhau, yêu cầu 100 hồ sơ mỗi mẫu. Hồ sơ không hợp lệ và bản sao y hệt làm giảm số hồ sơ dùng được (Bảng 3). Chúng tôi loại các đầu ra không qua kiểm tra sau ba lần thử và loại các bản sao y hệt của bất kỳ người thật nào trong S.

*Giai đoạn quyết định.* Với mỗi hồ sơ tổng hợp hợp lệ, chúng tôi yêu cầu mô hình trả lời từng câu hỏi sản phẩm theo đúng lời văn của bộ câu hỏi gốc. Chúng tôi rút một mức giá từ lưới 11 mức của sản phẩm. Vì không xác nhận được giá hiển thị cho từng người thật, chúng tôi rút giá cho người tổng hợp đều trên 11 mức (giả định A1). Chúng tôi dùng cùng seed giá cho mọi nhánh. Mô hình phải trả lời YES hoặc NO.

Ở nhánh chính (B0), không lời nhắc nào chứa câu trả lời mua thật. Chúng tôi cũng lấy câu trả lời của mô hình cho chính n hồ sơ thật (f_real), như nhánh lấy cảm hứng từ PPI yêu cầu.

Gọi ȳ là trung bình n câu trả lời thật và d̄ là trung bình các câu trả lời tổng hợp hợp lệ, cho cùng mẫu và sản phẩm.

### 4.3 Các bộ ước lượng
Mọi bộ ước lượng chỉ dùng S, văn bản sản phẩm và, khi được nêu rõ, thông tin từ giai đoạn phát triển.

* **Trung bình mẫu**, ȳ.
* **Co về 0.5 có tinh chỉnh** (shrink_k): (nȳ + 0.5k)/(n + k). Chúng tôi chọn k riêng cho từng n trên dữ liệu phát triển từ {0, 1, 2, 5, 10, 25, 50, 100}. Đây là nhánh đối chứng cho H1, H2a và H2b. Nhánh này không dùng đầu ra LLM, và tâm 0.5 không dùng dữ liệu sản phẩm nào; chỉ trọng số k được tinh chỉnh trên các sản phẩm phát triển.
* **H1, co về LLM** (combo): (nȳ + w d̄)/(n + w). Trọng số w là số người trả lời hiệu dụng. Với mỗi n, chúng tôi chọn w theo cùng lưới và cùng quy tắc như k. Khi w = 0, bộ ước lượng bằng trung bình mẫu.
* **H2a, LLM đã hiệu chỉnh độ lệch** (nhánh hiệu chỉnh): (nȳ + w d̄_cal)/(n + w), với d̄_cal = clip(d̄ − b_n, 0, 1). Ở đây b_n là độ lệch trung bình của d̄ trên các sản phẩm phát triển tại n đó. Chúng tôi tinh chỉnh w trên dữ liệu phát triển bằng các mốc neo loại-một-sản-phẩm (leave-one-product-out).
* **H2b, hiệu chỉnh độ lệch lấy cảm hứng từ PPI** (gọi tắt là nhánh PPI): clip(ȳ + λ(d̄ − f̄_real), 0, 1), trong đó f̄_real là câu trả lời trung bình của mô hình cho chính n người thật. Chúng tôi tinh chỉnh λ ∈ {0, 0.05, 0.1, 0.25, 0.5, 0.75, 1} trên dữ liệu phát triển. Số hạng d̄ − f̄_real đo chênh lệch giữa câu trả lời trung bình của mô hình cho hồ sơ tổng hợp và cho hồ sơ thật. Tham số λ quyết định cộng bao nhiêu phần chênh lệch đó vào ȳ. Khi λ = 1, nhánh này là trung bình tổng hợp đã hiệu chỉnh sai số của mô hình trên n người. Khi λ = 0, nó là trung bình mẫu. Nó không bao giờ co ȳ, trong khi đối chứng của nó luôn co. PPI tiêu chuẩn (Angelopoulos et al., 2023) cần các đơn vị thật không có nhãn. Chúng tôi sinh các đơn vị không có nhãn từ chính n người đó. Vì vậy, nhánh này không phải là PPI, và chúng tôi không tuyên bố bất kỳ bảo đảm hợp lệ nào của PPI. Với n nhỏ như vậy, bản thân phép hiệu chỉnh ước lượng được cũng nhiễu, nên chúng tôi dự kiến tinh chỉnh sẽ chọn λ gần 0.  
* **H3, prior học máy không dùng LLM** (prior XGBoost): (nȳ + k m̂)/(n + k), trong đó m̂ là trung bình dự đoán XGBoost cho n người trong S. Mô hình (Chen & Guestrin, 2016; độ sâu 3, 200 cây, tốc độ học 0.05) dùng 14 biến nhân khẩu học và log giá thông thường. Chúng tôi chỉ huấn luyện trên người và sản phẩm phát triển. Với mỗi dự đoán khi tinh chỉnh, chúng tôi loại cả người đó và sản phẩm đó khỏi dữ liệu huấn luyện, như ở giai đoạn kiểm định. Để làm vậy, chúng tôi dùng năm fold theo người và huấn luyện trên chín sản phẩm phát triển còn lại. Ở giai đoạn kiểm định, chúng tôi khớp mô hình một lần trên toàn bộ 6,790 câu trả lời phát triển, gồm cả hai nhóm phát triển và mười sản phẩm. Trước bước đó, câu trả lời của nhóm chuẩn phát triển chỉ được dùng để đánh giá các trọng số ứng viên khi tinh chỉnh. Không người hay sản phẩm kiểm định nào tham gia huấn luyện. Vì k được tinh chỉnh cho một mô hình học từ ít người hơn và chín sản phẩm, nó có thể không tối ưu cho mô hình cuối cùng. Bộ ước lượng đối chứng co về dev prior. Ở giai đoạn phát triển, dev prior là tỷ lệ mua trung bình của chín sản phẩm còn lại trong nhóm khung phát triển. Ở giai đoạn kiểm định, nó là tỷ lệ trung bình của mười sản phẩm phát triển trên cả hai nhóm phát triển. Như vậy, ở giai đoạn kiểm định, đối chứng dùng cùng người và cùng sản phẩm với prior XGBoost nhưng không có biến dự báo nhân khẩu học và giá. Khi tinh chỉnh, hai bên không khớp hoàn toàn: dev prior có dùng câu trả lời của những người trong S cho chín sản phẩm còn lại, trong khi mỗi dự đoán XGBoost đến từ một mô hình được khớp mà không có người đó. Chúng tôi bỏ biến loại sản phẩm vì không có loại sản phẩm kiểm định nào xuất hiện trong các sản phẩm phát triển. Để so sánh mô tả, chúng tôi cũng tính một prior logistic: hồi quy logistic có phạt L2, dùng cùng đầu vào, dữ liệu huấn luyện và cách tinh chỉnh như prior XGBoost.

Protocol cũng có hai đối chứng kỹ thuật để đánh giá tác động của việc thêm dòng mà không thêm thông tin: một bootstrap lấy mẫu lại S thành 100 dòng và một bộ sinh tham số rút 100 câu trả lời từ hậu nghiệm Beta. Chúng tôi đã chạy cả hai nhưng không báo cáo, vì bảng cấp dòng của chúng không được giữ trong đầu ra lưu trữ (Phụ lục D). Chúng tôi báo cáo mô tả bộ ước lượng kiểu Beta(1,1) cố định, (Σy + 1)/(n + 2).

### 4.4 Tinh chỉnh và đóng băng
Trên 10 sản phẩm phát triển, chúng tôi chọn từng trọng số riêng cho từng n: k cho shrink_k, w cho combo và nhánh hiệu chỉnh, λ cho nhánh PPI và k cho các prior trong H3. Với mỗi sản phẩm, chúng tôi lấy trung bình sai số bình phương qua các lần lặp. Sau đó chọn trọng số làm nhỏ nhất trung bình có trọng số bằng nhau của các sai số cấp sản phẩm này; nếu hòa, chọn giá trị nhỏ hơn.

Với n = 3, 5, 10, 20, 50, các giá trị đóng băng như sau. shrink_k: k = 5, 5, 5, 10, 5. combo: w = 1, 1, 1, 1, 0. Nhánh hiệu chỉnh dùng w = 2, 5, 5, 5, 5 với b_n = 0.332, 0.413, 0.401, 0.399, 0.441. Nhánh PPI: λ = 0.1, 0, 0.05, 0, 0. Prior XGBoost dùng k = 10 và dev prior dùng k = 5 ở mọi n.

Chúng tôi ghi các giá trị này vào một tệp và lưu SHA-256 của nó trong bản ghi phê duyệt kiểm định. Script kiểm định lặp lại phần tinh chỉnh trên dữ liệu phát triển và sẽ dừng nếu kết quả khác các giá trị đã đóng băng.

Hai giá trị đóng băng biến một nhánh thành trung bình mẫu ở giai đoạn kiểm định. Với combo, w = 0 tại n = 50. Với nhánh PPI, λ = 0 tại n = 5, 20 và 50. Trong các ô này, phép so sánh đo khác biệt giữa phép co và trung bình mẫu, không cho thông tin gì về dự báo của LLM.

### 4.5 Biến kết quả và quy tắc quyết định
Với mỗi mẫu, sản phẩm và nhánh, chúng tôi tính sai số bình phương SE = (ước lượng − θ̂_j)². Hiệu số ghép cặp là Δ = SE(đối chứng) − SE(nhánh), nên Δ dương nghiêng về nhánh được thử. Chúng tôi lấy trung bình Δ qua các lần lặp trong từng sản phẩm, rồi qua 10 sản phẩm với trọng số bằng nhau.

Khoảng tin cậy chính là bootstrap phân vị theo khối lần lặp với 10,000 lần rút (seed 0). Chúng tôi lấy mẫu lại nguyên từng lần lặp trong 30 lần lặp, nhờ đó cùng những người tham gia luôn đi cùng nhau qua các sản phẩm. Khoảng tin cậy có điều kiện trên khung đã rút, tỷ lệ chuẩn hữu hạn θ̂_j, trọng số và mô hình đã đóng băng, và 10 sản phẩm kiểm định. Chúng không bao gồm bất định do rút một tập phát triển mới hay đánh giá sản phẩm mới. Điều kiện 7-trên-10 và loại-một-sản-phẩm chỉ xử lý một phần các nguồn bất định này.

Tại mỗi n, một nhánh chỉ được coi là tốt hơn đối chứng nếu cả ba điều kiện đều đúng: khoảng tin cậy 95% của Δ nằm hoàn toàn trên 0, ít nhất 7 trên 10 sản phẩm được cải thiện, và trung bình nhỏ nhất khi loại từng sản phẩm phải lớn hơn 0. Nếu không, kết quả được xếp là "không chứng minh được cải thiện".

Trước khi áp dụng quy tắc này, mỗi ô LLM phải đạt các giới hạn hợp lệ kỹ thuật: hồ sơ không hợp lệ ≤ 20%, bản sao y hệt ≤ 20%, quyết định không hợp lệ ≤ 5%, và mỗi mẫu phải có ít nhất một hồ sơ hợp lệ. Ô nào vi phạm bất kỳ giới hạn nào là thất bại kỹ thuật và không được tính là bằng chứng ủng hộ hay chống lại LLM.

H1 là giả thuyết chính. Các giả thuyết phụ H2a, H2b và H3 được báo cáo không hiệu chỉnh đa so sánh và không thể thay đổi kết luận về H1.

Chúng tôi tính các chẩn đoán đặt trước mà không gọi mô hình thêm. Với d̄, chúng tôi đo độ lệch mức (trung bình d̄ − θ̂ qua các sản phẩm), tương quan hạng với θ̂ và căn sai số bình phương trung bình. Để kiểm tra giả định về giá, chúng tôi gán lại trọng số cho cùng các câu trả lời tổng hợp theo hai phân phối giá thực nghiệm. Một kết quả bị gắn cờ nếu Δ đổi dấu, hoặc nếu khoảng tin cậy 95% của mức thay đổi không chứa 0 và mức thay đổi lớn hơn 25% giá trị tuyệt đối của Δ. Để tách thành phần lấy mẫu và thành phần sinh trong phương sai của d̄, chúng tôi dùng một thiết kế con với n = 5 và 20, 10 lần lặp và hai lần sinh mỗi mẫu. Với mỗi sản phẩm, thành phần sinh là phương sai trung bình giữa hai lần sinh của cùng một mẫu. Thành phần lấy mẫu là phương sai qua các lần lặp của trung bình hai lần sinh, trừ đi một nửa thành phần sinh.

### 4.6 Quy trình nghiên cứu và các cơ chế bảo vệ
Chúng tôi lưu bản ghi bằng văn bản cho từng giai đoạn (Bảng 2). Phụ lục A ghi đầy đủ các điểm lệch so với kế hoạch ban đầu.

**Bảng 2. Các giai đoạn nghiên cứu**

| Giai đoạn (ngày, 2026) | Nội dung | Cổng kiểm soát trước giai đoạn tiếp theo |
| ----- | ----- | ----- |
| Protocol v1 (17/12) | Viết câu hỏi, đại lượng ước lượng, cách chia và phương pháp; tắt đại lượng theo giá sau khi kiểm tra dữ liệu | — |
| Các bản sửa protocol và mã, v1.1 đến v1.5 (17–18/12) | Sửa protocol và mã trước mọi lần gọi Qwen3-8B | Kiểm tra CPU trên dữ liệu thật với mã v1.4 trong Colab của tác giả: kiểm tra ngoài 47/47, kiểm tra chuẩn bị 16/16, hash phép chia không đổi |
| Baseline phát triển không dùng LLM (18/12) | Các nhánh co và nhánh đối chứng trên dữ liệu phát triển | Quy tắc phân tích LLM được viết trước mọi lần gọi Qwen3-8B (protocol v1.5): đối chứng chính đổi từ trung bình mẫu sang co có tinh chỉnh, lưới trọng số hiệu dụng, quy tắc quyết định, giới hạn hợp lệ |
| Pilot, K = 10 (18/12) | Chỉ đánh giá khả thi và chi phí: 40/40 hồ sơ và 180/180 quyết định hợp lệ; cổng trong lần chạy: kiểm tra ngoài 47/47, liên kết 6,790/6,790 | Ngân sách cho thấy engine dự kiến quá tốn; chuyển sang vLLM với cùng mô hình, lời nhắc và tham số lấy mẫu (v1.6); kiểm tra CPU trên dữ liệu thật với mã v1.6: kiểm tra ngoài 47/47, kiểm tra chuẩn bị 16/16, test vẫn khóa |
| Chạy phát triển chính (18/12) | Toàn bộ thiết kế trên người và sản phẩm phát triển | — |
| Kế hoạch giai đoạn kiểm định v1.7 (20/12) | Thêm H2a, H2b và H3 khi đã biết kết quả phát triển; đóng băng trọng số | Protocol được đóng băng và bản ghi mở khóa được viết theo chỉ thị của tác giả |
| Chạy kiểm định (20/12) | Toàn bộ thiết kế trên người và sản phẩm kiểm định, phân tích một lần với trọng số đóng băng | — |

Chúng tôi dùng ba cơ chế bảo vệ. Thứ nhất, chúng tôi không bao giờ ghi lại tệp phân chia, và mã báo lỗi nếu có tiến trình nào đọc kết quả kiểm định trước khi có bản ghi mở khóa.

Thứ hai, trước khi đọc kết quả kiểm định, chúng tôi đóng băng script phân tích và tệp tinh chỉnh của nó. Script này tạo ra mọi kết quả kiểm định trong Bảng 3 đến 5. Sau đó, chúng tôi tạo các bảng theo sản phẩm, loại-một-sản-phẩm và hiệp phương sai từ đầu ra đã lưu của lần chạy đó, không chạy lại phân tích. Sau khi đã biết kết quả kiểm định, chúng tôi tính bảng lưới λ và bảng đối chiếu trong Phụ lục D từ các ước lượng kiểm định đã lưu. Chúng tôi cũng tính các phép t-test theo sản phẩm (Mục 5.5), chẩn đoán dự báo cho hồ sơ thật (Mục 5.4) và phép so sánh với dev prior (Mục 6.2) từ kết quả theo sản phẩm đã lưu, và kiểm tra quyết định ra mắt (Mục 6.7) từ các ước lượng kiểm định đã lưu. Mọi kết quả bổ sung này chỉ mang tính khám phá hoặc mô tả, và không kết quả nào tham gia quy tắc quyết định.

Trên dữ liệu phát triển, chúng tôi tính một nhánh hiệu chỉnh loại-một-sản-phẩm và một phép hiệu chỉnh tổng hợp mang tính khám phá, bằng một script đã được commit trước khi đọc bất kỳ ước lượng nào. Kết quả này góp phần vào quyết định thêm H2a và H2b. Chúng tôi viết thêm hai script phát triển sau khi xem kết quả: một script kiểm tra đầu ra đã phân tích cú pháp, một script so sánh LLM với một hằng số cùng trọng số. Không script nào thay đổi ước lượng hay được dùng cho bất kỳ tuyên bố nào về kết quả kiểm định.

Thứ ba, dữ liệu mô phỏng và dữ liệu mẫu (fixture) chỉ được dùng để kiểm thử phần mềm.

Bốn điểm lệch so với kế hoạch ban đầu quan trọng nhất khi diễn giải kết quả. Phụ lục A liệt kê đầy đủ.

(1) Protocol ban đầu chọn trung bình mẫu thô làm đối chứng chính. Chúng tôi chuyển sang dùng co về 0.5 có tinh chỉnh làm đối chứng chính ở protocol v1.5, sau khi xem các baseline phát triển không dùng LLM và trước mọi lần gọi Qwen3-8B.

(2) Theo chỉ thị của tác giả, lần chạy phát triển chính bắt đầu trước khi đóng băng chính thức.

(3) Chúng tôi đặt các giả thuyết phụ sau khi xem kết quả phát triển. Khi đó, chúng tôi đã biết các nhánh hiệu chỉnh và nhánh sửa lệch mang tính khám phá không tốt hơn phép co trên dữ liệu phát triển. Kết quả phát triển của chúng chỉ là bản ghi tinh chỉnh. Chỉ kết quả kiểm định của chúng mang tính khẳng định (confirmatory).

(4) Ô phát triển tại n = 50 không đạt giới hạn hợp lệ (27.6% hồ sơ không hợp lệ). Dù vậy, chúng tôi vẫn tinh chỉnh và đóng băng trọng số của nó theo cùng quy tắc và ghi rõ là chúng đến từ một ô thất bại.

Chúng tôi đóng băng protocol một cách riêng tư bằng một hash được ghi lại, không đăng ký công khai, nên nghiên cứu được đặt trước (pre-specified) nhưng không đăng ký trước (preregistered). Tác giả phê duyệt từng giai đoạn bằng văn bản. Các cơ chế tự động bảo đảm phép chia và trọng số đóng băng.

## 5. Kết quả
### 5.1 Tính hợp lệ kỹ thuật
LLM tạo được đầu ra dùng được ở mọi n trong giai đoạn kiểm định, nhưng hai ô không đạt giới hạn hợp lệ đặt trước (Bảng 3). Tại n = 3, một trong 30 mẫu không có hồ sơ tổng hợp hợp lệ nào. Như đã định trước, các nhánh LLM dùng trung bình mẫu cho mẫu đó, và chúng tôi gắn cờ trường hợp này. Tại n = 50, tỷ lệ hồ sơ không hợp lệ là 20.9%, vượt giới hạn 20%. Theo kế hoạch phân tích, cả hai ô đều là thất bại kỹ thuật.

Mọi quyết định đều hợp lệ. Tại n = 3, một trong 2,439 hồ sơ qua được kiểm tra là bản sao y hệt của một người thật (0.04%). Các cỡ mẫu khác không có bản sao nào. Chúng tôi không điều tra nguyên nhân thất bại tại n = 3. Trong lần chạy phát triển tại n = 50, phần lớn hồ sơ không hợp lệ có nhóm tuổi nằm ngoài danh sách cho phép.

**Bảng 3. Tính hợp lệ kỹ thuật ở giai đoạn kiểm định**

| n | Hồ sơ không hợp lệ | Bản sao y hệt | Quyết định không hợp lệ | Mẫu không có hồ sơ hợp lệ | Ô hợp lệ |
| ----- | ----- | ----- | ----- | ----- | ----- |
| 3 | 18.7% | 0.04% | 0 | 1 trên 30 | Không |
| 5 | 17.2% | 0 | 0 | 0 | Có |
| 10 | 14.1% | 0 | 0 | 0 | Có |
| 20 | 13.5% | 0 | 0 | 0 | Có |
| 50 | 20.9% | 0 | 0 | 0 | Không |

### 5.2 Các nhánh LLM kém chính xác hơn phép co được tinh chỉnh ngang bằng (H1, H2a, H2b)
Không nhánh LLM nào đạt quy tắc quyết định ở bất kỳ n nào (Bảng 4, Hình 1). Ở mọi ô hợp lệ, các nhánh LLM kém chính xác hơn phép co được tinh chỉnh ngang bằng. Với H1, khoảng tin cậy nằm dưới 0 ở mọi ô hợp lệ. Sai số bình phương trung bình của combo cao hơn của shrink_k 120% tại n = 5, 51% tại n = 10 và 26% tại n = 20 (Δ × 1000 = −20.1, −6.5 và −2.3). Ở ô thất bại tại n = 3, Δ × 1000 là −30.7. Chỉ 1 đến 3 trên 10 sản phẩm nghiêng về LLM.

Hiệu chỉnh độ lệch (H2a) thu hẹp khoảng cách, nhưng Δ vẫn dưới 0 ở mọi n. Trong các ô hợp lệ, sai số của nó cao hơn của shrink_k 37%, 15% và 14%. Nhánh lấy cảm hứng từ PPI (H2b) có sai số cao nhất (cao hơn 169%, 71% và 42%). λ đóng băng của nó bằng 0 tại n = 5, 20 và 50 và tối đa 0.1 ở các n khác. Vì vậy, ước lượng của nó gần như giữ nguyên ở trung bình mẫu chưa co, trong khi đối chứng co về 0.5.

Theo quy tắc quyết định, H1, H2a và H2b là thất bại kỹ thuật tại n = 3 và 50 và không chứng minh được cải thiện tại n = 5, 10 và 20. Δ quan sát được cũng âm trong các ô thất bại, nhưng các ô này không cung cấp bằng chứng theo hướng nào.

**Bảng 4. Mọi nhánh LLM đều cho ước lượng tệ hơn phép co được tinh chỉnh ngang bằng, và prior không dùng LLM cũng không chứng minh được cải thiện (Δ × 1000 trên tập kiểm định; âm = nhánh kém chính xác hơn đối chứng của nó)**

| n | H1: combo so với shrink_k | H2a: nhánh hiệu chỉnh so với shrink_k | H2b: nhánh PPI so với shrink_k | H3: prior XGBoost so với dev prior |
| ----- | ----- | ----- | ----- | ----- |
| 3 | −30.7 [−38.0, −24.3]; 1/10 | −19.8 [−26.9, −13.9]; 2/10 | −55.7 [−66.7, −45.5]; 1/10 | −0.32 [−3.01, 2.39]; 6/10 |
| 5 | −20.1 [−24.3, −16.4]; 1/10 | −6.2 [−9.3, −3.6]; 3/10 | −28.5 [−34.1, −23.3]; 2/10 | −0.31 [−2.10, 1.41]; 5/10 |
| 10 | −6.5 [−8.4, −4.7]; 2/10 | −1.9 [−3.5, −0.4]; 4/10 | −9.0 [−11.2, −6.9]; 2/10 | +0.62 [−0.63, 1.92]; 7/10 |
| 20 | −2.3 [−3.3, −1.4]; 3/10 | −1.3 [−2.2, −0.4]; 3/10 | −3.7 [−5.3, −2.3]; 2/10 | −0.33 [−0.85, 0.21]; 7/10 |
| 50 | −0.56 [−0.79, −0.34]; 2/10 | −0.37 [−0.54, −0.21]; 7/10 | −0.56 [−0.79, −0.34]; 2/10 | −0.24 [−0.46, −0.003]; 5/10 |

*Ghi chú.* Mỗi cột nêu nhánh trước, đối chứng sau. H3 không dùng LLM. Ngoặc vuông: khoảng tin cậy 95% bootstrap theo khối lần lặp. "x/10": số sản phẩm mà nhánh có sai số thấp hơn. Các ô tại n = 3 và 50 của H1, H2a và H2b không đạt giới hạn kỹ thuật (Bảng 3). Tại n = 50, combo bằng trung bình mẫu (w = 0). Tại n = 5, 20 và 50, nhánh PPI bằng trung bình mẫu (λ = 0). Trong các ô hợp lệ, combo và nhánh hiệu chỉnh vẫn có sai số thấp hơn trung bình mẫu thô (Bảng 5).

Một số ô không kiểm định dự báo của LLM. Khi diễn giải dự báo của LLM, chúng tôi loại cả các ô thất bại kỹ thuật (n = 3 và 50) lẫn các ô mà trọng số đóng băng bằng 0 biến bộ ước lượng thành trung bình mẫu. Vì vậy, H1 và H2a được kiểm định tại n = 5, 10 và 20. Với H2b, LLM chỉ tham gia vào ước lượng tại n = 10 (λ = 0.05), và ngay ở đó phần lớn chênh lệch với shrink_k đến từ việc thiếu phép co (Mục 6.3). Kết luận của chúng tôi dựa trên các ô này, và tất cả đều không chứng minh được cải thiện. H3 không dùng LLM, nên được đánh giá ở mọi n. Bảng 6 ở Mục 6.6 đặt các kết quả này bên cạnh kết quả của các nghiên cứu trước.

![Hình 1](fig/fig1_hypotheses.png)
*Hình 1. Hiệu số ghép cặp Δ theo số người trả lời thật, cho bốn giả thuyết. Giá trị dưới 0 nghĩa là nhánh được nêu trước kém chính xác hơn đối chứng của nó. Điểm rỗng là các ô thất bại kỹ thuật.*

Việc chọn đối chứng làm thay đổi cách hiểu kết quả. Trong các ô hợp lệ kỹ thuật (n = 5, 10 và 20), combo đạt quy tắc quyết định khi so với trung bình mẫu (Δ × 1000 = 8.4, 2.2 và 1.4). Nhánh hiệu chỉnh cũng đạt quy tắc (22.2, 6.8 và 2.4). Nhánh PPI bằng trung bình mẫu ở mọi chỗ λ = 0. Các so sánh tương ứng ở ô thất bại chỉ mang tính mô tả: combo 27.1 tại n = 3; nhánh hiệu chỉnh 38.0 tại n = 3 và 0.19 tại n = 50. Một nghiên cứu chỉ lấy trung bình mẫu làm đối chứng sẽ báo cáo rằng LLM có lợi, ở cả combo lẫn nhánh hiệu chỉnh.

Tại n = 5, một hằng số 0.5 được gán cùng trọng số với LLM tốt hơn combo (Δ × 1000 = −5.3 [−8.7, −1.9], giá trị âm nghiêng về hằng số). Tại n = 10, hằng số có ước lượng điểm sai số thấp hơn, nhưng khoảng tin cậy chứa 0 (−1.2 [−2.4, 0.1]). Tại n = 20, hằng số kém hơn một chút, khoảng tin cậy cũng chứa 0 (+0.35 [−0.36, 1.06]). Ô thất bại tại n = 3 cũng nghiêng về hằng số (−6.1 [−12.0, −0.6]).

Hằng số này không chứa thông tin sản phẩm nào. Dù vậy, so với trung bình mẫu, nó vẫn giảm sai số nhiều hơn combo tại n = 5 và 10 (Δ × 1000 = 13.7 so với 8.4, và 3.4 so với 2.2). Tại n = 20, mức giảm của nó bằng khoảng ba phần tư mức giảm của combo (1.0 so với 1.4). Tại n = 10 và 20, chúng tôi không phân biệt được hai bộ ước lượng.

Bảng 5 và Hình 2 trình bày sai số của mọi nhánh.

**Bảng 5. Sai số bình phương trung bình theo nhánh ở giai đoạn kiểm định (trung bình theo sản phẩm)**

| n | Trung bình mẫu | Beta(1,1) | shrink_k | combo | 0.5 với w của combo | Hiệu chỉnh | PPI | Prior XGBoost | Prior logistic† | Dev prior |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| 3 | .0784 | .0317 | **.0205** | .0513 | .0452 | .0404 | .0762 | .0241 | .0243 | .0238 |
| 5 | .0453 | .0244 | .0168 | .0369 | .0316 | .0231 | .0453 | .0184 | **.0165** | .0181 |
| 10 | .0214 | .0157 | .0127 | .0191 | .0180 | .0146 | .0217 | .0128 | **.0124** | .0134 |
| 20 | .0125 | .0106 | **.0088** | .0111 | .0114 | .0100 | .0125 | .0104 | .0102 | .0101 |
| 50 | .0045 | .0042 | **.0039** | .0045 | .0045 | .0043 | .0045 | .0043 | .0043 | .0041 |

*Ghi chú.* Chữ đậm: sai số thấp nhất trong hàng. † Chỉ mang tính mô tả: prior logistic không thuộc giả thuyết nào. Các tỷ lệ phần trăm và căn sai số bình phương trung bình trong bài được tính từ số chưa làm tròn.

Tính theo điểm phần trăm, căn sai số bình phương trung bình tại n = 5, 10 và 20 là 13.0, 11.3 và 9.4 với shrink_k; 15.2, 12.1 và 10.0 với nhánh hiệu chỉnh; 19.2, 13.8 và 10.5 với combo; 21.3, 14.6 và 11.2 với trung bình mẫu.

![Hình 2](fig/fig2_mse.png)
*Hình 2. Sai số bình phương trung bình theo nhánh (thang log).*

### 5.3 Prior từ nhân khẩu học và giá thông thường cũng không giúp ích (H3)
Prior XGBoost không tốt hơn dev prior ở bất kỳ n nào (Bảng 4). Khoảng tin cậy của nó chứa 0 tại n = 3 đến 20 và nằm ngay dưới 0 tại n = 50 (Δ × 1000 = −0.24 [−0.46, −0.003]). Ở giai đoạn phát triển, prior XGBoost có vẻ tốt hơn phép co một chút. Kết quả đó đến từ tinh chỉnh trong mẫu và không lặp lại trên các sản phẩm kiểm định.

Cả prior XGBoost lẫn dev prior đều không tốt hơn phép co đơn giản về 0.5 theo quy tắc quyết định. Prior logistic cũng không tốt hơn dev prior theo quy tắc. Tại n = 5 và 10, khoảng tin cậy của nó chỉ vừa đủ chứa 0 (cận dưới của Δ × 1000 là −0.07 và −0.01). Chúng tôi không áp dụng quy tắc quyết định cho phép so sánh giữa prior logistic và shrink_k. Về mặt mô tả, prior logistic có ước lượng điểm sai số thấp hơn shrink_k một chút tại n = 5 và 10 (Bảng 5).

Đây là một phép thử hẹp về học máy. Giá thông thường là đặc trưng sản phẩm duy nhất của mô hình. Với mười sản phẩm phát triển, mô hình chỉ có mười mức giá để học xem ý định mua khác nhau thế nào giữa các sản phẩm. Kết quả này không cho thấy rằng một mô hình có nhiều thông tin sản phẩm hơn, được huấn luyện trên nhiều sản phẩm hơn hẳn, sẽ thất bại.

### 5.4 Vì sao LLM không giúp ích: độ lệch mức lớn và khả năng xếp hạng chỉ ở mức trung bình
Người trả lời tổng hợp trả lời Có thường xuyên hơn nhiều so với người thật. Trong các ô hợp lệ kỹ thuật (n = 5, 10 và 20), độ lệch mức của d̄ là +36 đến +38 điểm phần trăm, và căn sai số bình phương trung bình trên mọi mẫu và sản phẩm là 45 đến 46 điểm. Tỷ lệ thật dao động từ 0.19 đến 0.83, trung bình 0.49. Trên mọi n, kể cả các ô thất bại, độ lệch mức từ +27 đến +40 điểm và căn sai số bình phương trung bình từ 42 đến 46 điểm.

Tại n = 10, d̄ vượt 0.9 ở bảy trên mười sản phẩm. Chênh lệch lớn nhất là Bud Light (thùng 24), với 18.9% người thật và 90.8% người tổng hợp trả lời Có (Hình 3). Mô hình dự báo thấp hơn thực tế chỉ ở một sản phẩm, hộp Capri Sun 30 gói (0.107 so với 0.353).

![Hình 3](fig/fig3_ai_vs_truth.png)
*Hình 3. Tỷ lệ mua thật và tỷ lệ mua tổng hợp trung bình tại n = 10, theo sản phẩm kiểm định.*

Vì hiệu chỉnh có thể loại bỏ một độ lệch hằng, thứ tự xếp hạng sản phẩm cho biết rõ hơn mô hình phân biệt các sản phẩm tốt đến đâu. Tương quan hạng giữa d̄ và θ̂ trên mười sản phẩm kiểm định là 0.50 đến 0.65 trong các ô hợp lệ (0.43 đến 0.67 trên mọi n). Với mười sản phẩm, các ước lượng này không chính xác, và chúng tôi chỉ báo cáo mô tả.

Khi mô hình trả lời thay cho chính những người thật trong S (f̄_real), dự báo bớt cực đoan hơn so với hồ sơ tổng hợp nhưng vẫn quá cao. Trong các ô hợp lệ, f̄_real vượt tỷ lệ thật ở chín trên mười sản phẩm. Độ lệch mức của nó là +19 đến +21 điểm và tương quan hạng là 0.56 đến 0.67. Để so sánh hai dự báo, trước hết chúng tôi lấy trung bình dự báo của từng sản phẩm qua 30 mẫu. Tính theo cách đó, căn sai số bình phương trung bình là 25 đến 26 điểm với f̄_real và 44 đến 45 điểm với d̄. Thay hồ sơ thật bằng hồ sơ tổng hợp làm dự báo tăng thêm 15 đến 19 điểm. Điều này gợi ý rằng cả giai đoạn quyết định lẫn giai đoạn hồ sơ đều góp phần vào độ lệch lên trên. Ngay cả với hồ sơ thật, dự báo vẫn kém chính xác hơn một hằng số 0.5, vốn có sai số 16 điểm trên mười sản phẩm này.

Dưới một giả định minh họa rằng hiệp phương sai bằng 0, trung bình tổng hợp chỉ có giá trị tương đương khoảng một người trả lời thật (1.08 đến 1.11 trong các ô hợp lệ kỹ thuật). Chúng tôi tính con số này bằng v/x², trong đó v = 0.224 là phương sai trung bình của một câu trả lời thật và x là căn sai số bình phương trung bình (RMSE) của d̄. Nó cho biết số cuộc phỏng vấn trực tiếp có cùng sai số bình phương. Hiệp phương sai quan sát giữa ȳ và d̄ nhỏ nhưng khác 0 (0.0022, 0.0004 và 0.0003 tại n = 5, 10 và 20). Vì vậy, con số "tương đương một người" chỉ để minh họa, không đo một mức cải thiện quan sát được. Trên cùng thang đó, một hằng số 0.5 có giá trị tương đương khoảng 8.6 người trả lời với tập sản phẩm này.

Trong thiết kế con về phương sai (10 lần lặp, hai lần sinh mỗi mẫu), độ biến thiên của d̄ giữa các lần sinh nhỏ so với độ biến thiên giữa các mẫu người thật. Hai thành phần này là 0.00076 và 0.0113 tại n = 5, và 0.00055 và 0.0053 tại n = 20. Vì vậy, sinh thêm câu trả lời tổng hợp từ cùng những người đó sẽ không giải quyết được vấn đề.

Hồ sơ tổng hợp cũng kém đa dạng hơn hẳn hồ sơ thật. Trong các ô hợp lệ kỹ thuật (n = 5, 10 và 20), entropy trung bình theo từng trường là 0.29 đến 0.50 với hồ sơ tổng hợp và 0.90 đến 1.21 với n người thật mà chúng dựa vào (0.27 đến 0.54 và 0.66 đến 1.27 trên mọi n). Trung bình hai hồ sơ tổng hợp trùng nhau ở 70% đến 82% số trường (67% đến 83% trên mọi n). Trung bình, 83 đến 86 trong 100 hồ sơ được yêu cầu cho mỗi mẫu là hợp lệ, nhưng chỉ 26 đến 54 hồ sơ trong số đó là khác nhau (79 đến 86 và 23 đến 56 trên mọi n).

Phép kiểm tra giả định về giá, áp dụng cho H1, không gắn cờ phép so sánh nào trong 10 phép. Gán lại trọng số theo từng trường giá ứng viên chỉ làm Δ × 1000 thay đổi tối đa 0.09. Trên các sản phẩm phát triển, khoảng cách biến phân toàn phần (total variation) giữa phân phối giá đều được giả định và phân phối thực nghiệm của từng trường giá ứng viên tối đa là 0.063 (trung vị 0.046 và 0.047).

Các chẩn đoán dự báo này đưa ra một giải thích hợp lý cho kết quả của H1 đến H2b. Chúng không phải là một phép phân rã sai số ước lượng chính thức.

### 5.5 Kết quả theo sản phẩm
Với H1, không sản phẩm đơn lẻ nào quyết định kết quả tổng. Combo có sai số cao hơn shrink_k ở chín trên mười sản phẩm tại n = 5, tám tại n = 10 và bảy tại n = 20 (Phụ lục C). Sản phẩm duy nhất mà combo tốt hơn ở mọi n là trứng Eggland's Best, với tỷ lệ thật 0.83, xa 0.5 nhất. Các trường hợp combo tốt hơn khác là Bud Light tại n = 10 và 20 và nước giặt Purex tại n = 20 (và tại n = 50, nơi combo bằng trung bình mẫu).

Ba sản phẩm này có tỷ lệ thật nằm ngoài khoảng 0.35 đến 0.65. Những trường hợp này cho biết nhiều về bộ ước lượng đối chứng hơn là về độ chính xác của dự báo LLM. Trọng số trong combo tương ứng với một người trả lời giả (không có tại n = 50), trong khi shrink_k gán tương đương năm hoặc mười người trả lời giả cho giá trị 0.5.

Xét Bud Light, với tỷ lệ thật 0.19 và tỷ lệ tổng hợp 0.91 tại n = 10. Độ lệch kỳ vọng khoảng (0.91 − 0.19)/11 ≈ 0.065 với combo và (0.5 − 0.19) × 5/15 ≈ 0.10 với shrink_k. Dù combo giữ lại nhiều nhiễu lấy mẫu hơn, trong ví dụ này độ lệch lớn hơn của shrink_k vượt nhẹ phần phương sai nhỏ hơn của nó. Nếu coi tỷ lệ tổng hợp là cố định, sai số bình phương kỳ vọng khoảng 0.0169 với combo và 0.0176 với shrink_k. Vì vậy, combo cho kết quả tốt hơn dù dự báo của LLM sai 72 điểm.

Với H1, cả hai đầu của khoảng các trung bình loại-một-sản-phẩm đều âm ở mọi ô hợp lệ. Các trung bình lớn nhất là −18.4, −5.8 và −1.6 × 10⁻³ tại n = 5, 10 và 20. Loại bất kỳ sản phẩm nào cũng không đổi dấu kết quả. Với H2a, khoảng này cắt qua 0 tại n = 10 và 20 (lớn nhất +0.23 và +0.27 × 10⁻³), nên kết quả kém vững hơn. Với H2b, khoảng này luôn dưới 0.

Các khoảng tin cậy trong Bảng 4 giữ cố định mười sản phẩm kiểm định và cho biết kết quả sẽ thay đổi ra sao với những mẫu người trả lời khác. Để kiểm tra thêm, ngoài protocol và mang tính khám phá, sau khi đã biết kết quả kiểm định, chúng tôi cũng xem kết quả có thể thay đổi ra sao giữa các sản phẩm. Chúng tôi áp dụng t-test ghép cặp cho mười trung bình Δ theo sản phẩm (9 bậc tự do, hai phía, không hiệu chỉnh đa so sánh). Với H1, kết quả là t = −3.90 (p = 0.004) tại n = 5, t = −2.88 (p = 0.018) tại n = 10 và t = −1.03 (p = 0.33) tại n = 20. Với H2a, không ô hợp lệ nào đạt mức 5% (p = 0.19, 0.43 và 0.56), dù cả ba khoảng tin cậy trong Bảng 4 đều nằm dưới 0. Với H2b tại n = 10, t = −3.54 (p = 0.006), nhưng phần lớn chênh lệch đó đến từ việc thiếu phép co (Mục 6.3). Các phép kiểm định này chỉ cho một đánh giá sơ bộ, vì chỉ có mười sản phẩm, chúng dùng chung các mẫu người trả lời, và một sản phẩm có thể chi phối kết quả. Tại n = 20, trứng Eggland's Best chiếm 68% độ biến thiên của các chênh lệch H1. Các phép kiểm định gợi ý rằng phần thiệt ở H1 có thể lặp lại ở các sản phẩm khác cùng loại tại n = 5 và 10. Với H1 tại n = 20 và với H2a, bằng chứng ngoài mười sản phẩm này chưa rõ ràng.

### 5.6 Giai đoạn phát triển và kiểm định khớp nhau
Với H1, chênh lệch trên các sản phẩm kiểm định gần với chênh lệch trên các sản phẩm phát triển. Δ × 1000 ở giai đoạn phát triển là −31.3, −20.8, −5.9, −2.6 và −0.5 cho n = 3 đến 50; giá trị kiểm định tương ứng là −30.7, −20.1, −6.5, −2.3 và −0.56. Tại n = 50, cả hai đều so trung bình mẫu với phép co, vì w = 0. Các dự báo khác nhau nhiều hơn giữa hai giai đoạn. Trên các sản phẩm phát triển, chúng có độ lệch mức lớn hơn (+33 đến +44 điểm) và tương quan hạng thấp hơn (0.30 đến 0.38).

## 6. Thảo luận
### 6.1 Kết quả nói lên điều gì
Trong thử nghiệm của chúng tôi với mười sản phẩm, mỗi sản phẩm 5 đến 20 người trả lời, các ước lượng dùng người trả lời tổng hợp từ mô hình này kém chính xác hơn một phép điều chỉnh đơn giản không cần LLM. Các câu trả lời do LLM sinh thêm cung cấp rất ít thông tin dùng được cho các bộ ước lượng chúng tôi kiểm định. Dưới giả định minh họa hiệp phương sai bằng 0, trung bình tổng hợp chỉ tương đương khoảng một người trả lời thật. Một hằng số 0.5 với cùng trọng số tốt hơn phép co về trung bình tổng hợp tại n = 5, và chúng tôi không phân biệt được hai cách tại n = 10 và 20.

Trong các nhánh khẳng định, co về 0.5 có tinh chỉnh có sai số thấp nhất ở mọi ô hợp lệ. Prior logistic (chỉ mô tả) có sai số thấp hơn một chút tại n = 5 và 10 (lần lượt 0.0165 so với 0.0168 và 0.0124 so với 0.0127).

Sinh thêm câu trả lời có thể giảm biến thiên ngẫu nhiên giữa các lần sinh, nhưng đó không phải nguồn sai số chính của dự báo. Dự báo có độ lệch lên trên đáng kể và thay đổi theo sản phẩm. Thứ tự xếp hạng sản phẩm của chúng chỉ tương quan vừa phải với thứ tự thật. Một mô hình có thể chứa thông tin hữu ích về sản phẩm mà vẫn là một đích co (shrinkage target) kém. Kết quả của chúng tôi cho thấy LLM là một đích co kém trong bối cảnh này, nhưng chưa trả lời được LLM chứa bao nhiêu thông tin về sản phẩm.

### 6.2 Vì sao nhánh đối chứng quan trọng
Co về LLM có vẻ hữu ích khi so với trung bình mẫu thô ở cả ba cỡ mẫu hợp lệ và tại n = 3 (một ô thất bại). Khi so với phép co thống kê được tinh chỉnh trên cùng dữ liệu, cùng lưới và cùng quy tắc chọn, nó kém hơn ở mọi ô hợp lệ.

Vì vậy, phần lớn mức cải thiện so với trung bình mẫu đến từ chính phép co. Khi n rất nhỏ, co về một giá trị gần giữa khoảng hợp lý thường bớt được nhiều phương sai hơn phần độ lệch bình phương thêm vào. Lợi ích này không được bảo đảm. Một tâm co xa tỷ lệ thật thêm vào độ lệch bình phương có thể lớn hơn phần phương sai được giảm. Khi tinh chỉnh ngang bằng, co về LLM kém chính xác hơn co về 0.5 ở phần lớn sản phẩm (Phụ lục C).

Một đánh giá chỉ báo cáo cải thiện so với trung bình mẫu sẽ trộn lẫn thông tin trong mô hình với hiệu ứng điều chuẩn (regularisation) mà prior nào cũng mang lại. Muốn tách hai hiệu ứng này cần một nhánh đối chứng được tinh chỉnh ngang bằng không dùng đầu ra mô hình, và một hằng số được gán cùng trọng số với LLM.

Hiệu quả của co về 0.5 cũng phụ thuộc vào các sản phẩm được nghiên cứu. Giá trị 0.5 có thể đặc biệt thuận lợi với tập kiểm định này, nơi tỷ lệ thật trung bình là 0.49 và bảy trên mười tỷ lệ nằm trong khoảng 0.35 đến 0.65. Dev prior cho phép kiểm tra điều đó, vì tâm của nó (0.426) chỉ được tính từ các sản phẩm phát triển. Co về LLM cũng có sai số cao hơn đối chứng này, với sai số bình phương trung bình 0.0369 so với 0.0181 tại n = 5, 0.0191 so với 0.0134 tại n = 10 và 0.0111 so với 0.0101 tại n = 20. Nó có sai số cao hơn ở lần lượt chín, tám và tám trên mười sản phẩm. Nhánh hiệu chỉnh kém hơn tại n = 5 và 10 (0.0231 và 0.0146) và có sai số gần bằng dev prior tại n = 20 (0.0100 so với 0.0101).

Các phép so sánh này không được lên kế hoạch trước và không có khoảng tin cậy bootstrap. Trong các phép t-test ghép cặp mang tính khám phá theo sản phẩm, chỉ chênh lệch giữa combo và dev prior tại n = 5 đạt mức 5% (p = 0.014, 0.069 và 0.52 tại n = 5, 10 và 20). Chúng gợi ý rằng kết quả của H1 tại n = 5 không phụ thuộc vào giá trị 0.5, còn chênh lệch tại n = 10 và 20 kém chắc chắn hơn. Phép kiểm tra này cũng có giới hạn. Dev prior 0.426 chỉ thấp hơn tỷ lệ thật trung bình của các sản phẩm kiểm định (0.491) 6.5 điểm. Vì vậy, phép so sánh không cho biết các bộ ước lượng sẽ hoạt động thế nào với những sản phẩm có tỷ lệ xa một nửa. Với các sản phẩm đó, một tâm ước lượng từ các sản phẩm tương đương sẽ là đối chứng công bằng hơn, và khoảng cách với LLM có thể nhỏ hơn hoặc lớn hơn.

### 6.3 Hiệu chỉnh và sửa lệch không cứu được LLM
Cả hai phép điều chỉnh đặt trước đều không thay đổi kết luận. Trừ đi độ lệch trung bình trên các sản phẩm phát triển thu hẹp chênh lệch sai số, nhưng không loại được độ lệch riêng của từng sản phẩm. Trước hiệu chỉnh, độ lệch của tỷ lệ tổng hợp dao động từ −25 đến +72 điểm giữa các sản phẩm tại n = 10. Hiệu chỉnh cũng làm thay đổi trọng số được chọn (w = 5 thay vì 1 ở hầu hết các n). Vì vậy, thiết kế của chúng tôi không tách được tác động của việc điều chỉnh độ lệch với tác động của việc tăng trọng số.

Phép hiệu chỉnh lấy cảm hứng từ PPI có một điểm yếu về cấu trúc bên cạnh điểm yếu về thống kê. Trong PPI tiêu chuẩn, các đơn vị có nhãn và không có nhãn đến từ cùng một tổng thể, nên câu trả lời trung bình của mô hình có cùng kỳ vọng ở cả hai nhóm. Khi đó, với bất kỳ λ cố định nào, một số hạng như λ(d̄ − f̄_real) có trung bình bằng 0 và chỉ làm thay đổi phương sai. Trong nhánh của chúng tôi, chính mô hình sinh ra các hồ sơ không có nhãn. Tỷ lệ trả lời Có của nó cho các hồ sơ này cao hơn cho người thật 15 đến 19 điểm (Mục 5.4), nên λ dương tính trung bình sẽ thêm độ lệch lên trên. Nhánh này cũng không co trung bình mẫu, trong khi đối chứng của nó có co. Tại n = 10, ô hợp lệ duy nhất có λ lớn hơn 0, phần hiệu chỉnh hầu như không làm thay đổi sai số của trung bình mẫu (0.0217 so với 0.0214). Việc thiếu phép co chiếm khoảng 97% chênh lệch sai số so với shrink_k (0.0087 trên 0.0090). Phần này sẽ vẫn còn nếu phần hiệu chỉnh bằng 0. Vì vậy, H2b cho biết rất ít về lượng thông tin mà LLM mang lại. Với n nhỏ, sai số của mô hình trên người thật cũng được ước lượng kém chính xác. Tinh chỉnh trên dữ liệu phát triển gán cho phép hiệu chỉnh rất ít hoặc không có trọng số.

Các kết quả này chỉ liên quan đến những phép hiệu chỉnh cụ thể chúng tôi đã thử. Chúng không chứng minh rằng các phương pháp PPI hay khử lệch sẽ thất bại khi áp dụng với đơn vị thật không có nhãn hoặc với nhiều nhiệm vụ.

### 6.4 Hàm ý thực tiễn
Với một doanh nghiệp có năm người trả lời mỗi sản phẩm, sai số điển hình (căn sai số bình phương trung bình) của tỷ lệ mua ước lượng là 13.0 điểm phần trăm với phép co có tinh chỉnh và 19.2 điểm với phép co về LLM. Tính trước khi làm tròn, chênh lệch là 6.2 điểm tại n = 5, 2.6 điểm tại n = 10 và 1.2 điểm tại n = 20. Như vậy, một prior minh bạch cho kết quả tốt hơn người trả lời tổng hợp do một mô hình trọng số mở cỡ nhỏ sinh ra chỉ từ thông tin nhân khẩu học. Chỉ xét độ chính xác, kết quả của chúng tôi không cho một doanh nghiệp nhỏ lý do nào để trả tiền cho người trả lời tổng hợp từ loại mô hình và hồ sơ này. Trong thử nghiệm của chúng tôi, thêm các câu trả lời giả kéo ước lượng về một nửa đã giảm sai số bình phương của trung bình mẫu 74% tại n = 3 và 30% tại n = 20. Chúng tôi chọn độ mạnh của phép co trên các sản phẩm phát triển, vốn đến từ cùng một khảo sát. Muốn làm như vậy, một doanh nghiệp sẽ cần dữ liệu về các sản phẩm tương đương trong quá khứ.

Doanh nghiệp không có dữ liệu đó vẫn có thể dùng quy tắc Beta(1,1) không tinh chỉnh, tức là thêm một Có và một Không. Trong thử nghiệm của chúng tôi, quy tắc này giảm sai số bình phương của trung bình mẫu 60% tại n = 3 và 15% tại n = 20. Nó cũng có sai số thấp hơn combo ở mọi ô hợp lệ (15.6 so với 19.2 điểm tại n = 5, 12.5 so với 13.8 tại n = 10 và 10.3 so với 10.5 tại n = 20). Nhánh hiệu chỉnh có sai số thấp hơn quy tắc này một chút (15.2, 12.1 và 10.0 điểm). Tuy nhiên, hiệu chỉnh cũng cần các sản phẩm tương đương trong quá khứ. Doanh nghiệp có dữ liệu như vậy có thể tinh chỉnh độ mạnh của phép co, và trong thử nghiệm của chúng tôi, cách này cho ước lượng còn chính xác hơn. Lợi ích của bất kỳ tâm cố định nào phụ thuộc vào việc nó gần tỷ lệ thật đến đâu.

Với một sản phẩm dự kiến có ít người mua, co về 0.5 có thể thêm vào nhiều sai số hơn mức giảm được. Dưới một mô hình nhị thức đơn giản, theo kỳ vọng, điều này xảy ra khi tỷ lệ thật dưới khoảng 0.12 đến 0.14 với quy tắc Beta(1,1) và khoảng 0.17 đến 0.28 với các trọng số đóng băng của shrink_k (k = 5 hoặc 10), tùy n. Điều tương tự xảy ra đối xứng khi tỷ lệ gần 1. Một tâm thấp hơn, ước lượng từ các sản phẩm tương đương, là lựa chọn an toàn hơn.

Các kết quả này nói về độ chính xác của ước lượng. Protocol không có thước đo nào về chất lượng quyết định hay lợi nhuận. Mục 6.7 báo cáo một kiểm tra khám phá về quyết định ra mắt. Các nhà cung cấp người trả lời tổng hợp nên chứng minh ước lượng của họ tốt hơn một baseline như vậy trên các sản phẩm giữ lại. Chỉ tốt hơn trung bình mẫu thô, hay khớp với phân phối tổng thể, là chưa đủ.

### 6.5 Điều gì có thể thay đổi kết quả
Kết luận của chúng tôi áp dụng cho một mô hình trọng số mở cỡ nhỏ, hồ sơ chỉ gồm thông tin nhân khẩu học và một câu hỏi mua nhị phân. Mô hình lớn hơn hoặc lịch sử cá nhân phong phú hơn, như persona của Twin-2K-500, có thể giảm độ lệch mức. Hỏi qua độ tương đồng văn bản thay vì câu hỏi Có/Không trực tiếp, hoặc hiệu chỉnh trên nhiều sản phẩm hơn, cũng có thể giảm độ lệch. Trong Rennard và Xypolopoulos (2026), các LLM hàng đầu, khi không được cho kết quả khảo sát, có giá trị bằng 13 đến 29 cuộc phỏng vấn mỗi nhóm con với câu hỏi ý kiến. Thước đo của họ, cũng như con số khoảng một người trả lời của chúng tôi (Mục 5.4), là số cuộc phỏng vấn trực tiếp có cùng sai số bình phương. Một dự báo có chất lượng như vậy sẽ hữu ích ở các cỡ mẫu của chúng tôi. Vì vậy, không nên suy rộng kết quả của chúng tôi sang các mô hình lớn hơn khi chưa kiểm định. Các nhà nghiên cứu có thể kiểm định từng khả năng bằng cùng phép chia, trọng số đóng băng và các nhánh đối chứng như thiết kế của chúng tôi.

### 6.6 So sánh với các nghiên cứu trước
Bảng 6 đặt kết quả của chúng tôi bên cạnh các nghiên cứu trước. Vì các nghiên cứu này khác nhau về biến kết quả, đơn vị và thước đo sai số, người đọc có thể so sánh hướng của các kết quả nhưng không so sánh được độ lớn. Reusens et al. (2026) so sánh đường cầu chứ không so sánh các bộ ước lượng, nên không có trong bảng.

**Bảng 6. Ước lượng có dùng LLM trong nghiên cứu này và các nghiên cứu trước, theo đối chứng**

| Nghiên cứu và bối cảnh | Cách dùng LLM | So với baseline thống kê | So với chỉ dùng câu trả lời thật |
| ----- | ----- | ----- | ----- |
| Nghiên cứu này: ý định mua của 10 sản phẩm giữ lại; 5, 10 hoặc 20 người trả lời mỗi sản phẩm | Co trung bình mẫu về tỷ lệ tổng hợp (H1) | Tệ hơn phép co được tinh chỉnh ngang bằng: sai số bình phương cao hơn 120%, 51% và 26% | Tốt hơn: sai số bình phương thấp hơn 19%, 10% và 11% |
| Nghiên cứu này: như trên | Hiệu chỉnh tỷ lệ tổng hợp bằng các sản phẩm khác trước khi co (H2a) | Tệ hơn phép co được tinh chỉnh ngang bằng: cao hơn 37%, 15% và 14% | Tốt hơn: thấp hơn 49%, 32% và 20% |
| Kim (2026): sử dụng truyền thông ở 14 phân khúc nhân khẩu học có quan sát; tổng 50 đến 800 người trả lời | Panel tổng hợp làm prior cố định | Tệ hơn hồi quy đa cấp ở mọi mức ngân sách: sai số tuyệt đối trung bình 9.8 đến 10.3 so với 8.8 điểm tại 50 người, 3.6 đến 3.8 so với 3.0 tại 800 | Tốt hơn ở mọi mức ngân sách: ước lượng trực tiếp là 13.0 điểm tại 50 và 4.7 tại 800 |
| Kim (2026): các phân khúc không có quan sát | Panel tổng hợp làm prior cố định | Tệ hơn hồi quy đa cấp ở mọi mức ngân sách: luôn ở 13.7 đến 14.4 điểm, so với 11.1 tại 50 và 4.6 tại 800 | — |
| Kim (2026): các phân khúc không có quan sát, phân tích khám phá | Panel tổng hợp làm biến hiệp phương trong hồi quy đa cấp | Tốt hơn chỉ dùng hồi quy: thấp hơn 0.9 đến 2.8 điểm ở mọi mức ngân sách với một LLM; thấp hơn 0.5 đến 0.8 điểm, chỉ tại 50 và 100, với LLM còn lại | — |
| Rennard và Xypolopoulos (2026): ý kiến của nhóm con; 100 người trả lời mỗi câu hỏi, trung vị năm người mỗi nhóm con | LLM không được cho kết quả khảo sát | Tệ hơn việc dùng kết quả chung của mẫu cho mọi nhóm con; đáng 13 đến 29 cuộc phỏng vấn mỗi nhóm con | — |
| Rennard và Xypolopoulos (2026): như trên | Bộ ước lượng lai có neo | Tốt hơn hồi quy đa cấp: sai số bình phương thấp hơn 25 đến 31% với mô hình chính, cải thiện ít hơn với bốn mô hình khác | — |
| Krsteski et al. (2026): ước lượng khảo sát | Câu trả lời LLM được hiệu chỉnh bằng câu trả lời của người | — | Tốt hơn: cỡ mẫu hiệu dụng lớn hơn tối đa 14% |

*Ghi chú.* Dấu gạch nghĩa là chúng tôi không tìm thấy phép so sánh đó trong nguồn. Ước lượng trực tiếp trong Kim (2026) chỉ dùng câu trả lời của chính phân khúc đó.

Kết quả gần với chúng tôi nhất là phân tích của Kim (2026) ở các phân khúc có quan sát. Ở đó, cũng như trong thử nghiệm của chúng tôi, co về một tỷ lệ tổng hợp tốt hơn chỉ dùng câu trả lời thật nhưng kém chính xác hơn baseline thống kê ở mọi cỡ mẫu. Mọi sản phẩm trong thử nghiệm của chúng tôi đều có câu trả lời thật. Vì vậy, điểm tương đồng này không áp dụng cho các phân khúc không có quan sát của Kim, nơi prior cố định chỉ trả về tỷ lệ tổng hợp thô.

Kết quả của chúng tôi cũng nhất quán với điều kiện mà Rennard và Xypolopoulos (2026) không cho LLM biết kết quả khảo sát nào. Chúng không mâu thuẫn với mức cải thiện của bộ ước lượng lai có neo, vốn không được chúng tôi kiểm định. Trong bộ ước lượng đó, mẫu cung cấp mức chung và LLM chỉ ước lượng từng nhóm con lệch khỏi mức ấy bao nhiêu. Trong H1, phép thử chính của chúng tôi, chính LLM cung cấp mức. Nghiên cứu của họ cũng dùng các LLM hàng đầu và ước lượng ý kiến của nhóm con, không phải ý định mua sản phẩm.

Ở cả hai nghiên cứu, các bộ ước lượng mà thông tin tổng hợp có ích đều lấy mức từ dữ liệu thật và dùng câu trả lời tổng hợp cho khác biệt giữa các đơn vị. Cả hai nghiên cứu cũng dùng thông tin tổng hợp trong một hồi quy hoặc lấy trung bình nó với ước lượng của một hồi quy, nên không nghiên cứu nào tách riêng được tác động của cách xác định mức. Chính kết quả của chúng tôi cũng cho thấy cần thận trọng. H2a đã bỏ một độ lệch trung bình và, ngoài việc cắt về khoảng từ 0 đến 1, giữ lại khác biệt giữa các sản phẩm của LLM, nhưng vẫn kém chính xác hơn shrink_k ở mọi ô hợp lệ, và độ lệch còn lại dao động rất lớn giữa các sản phẩm (Mục 6.3). Dự báo của chúng tôi xếp hạng sản phẩm ở mức trung bình (tương quan hạng 0.50 đến 0.65 trong các ô hợp lệ, 0.30 đến 0.38 ở giai đoạn phát triển), nhưng với mười sản phẩm, tương quan này không chính xác. Có thể đáng thử một bộ ước lượng dùng câu trả lời thật để xác định mức chung, đồng thời ước lượng xem nên đặt bao nhiêu trọng số vào khác biệt giữa các sản phẩm mà LLM dự đoán. Phân tích trên đầu ra hiện có sẽ là hậu kiểm (post hoc), nên chúng tôi để lại cho một nghiên cứu được đặc tả riêng.

### 6.7 Quyết định ra mắt sản phẩm (khám phá)
Doanh nghiệp có thể không quan tâm nhiều đến tỷ lệ mua chính xác bằng việc tỷ lệ đó có đủ cao để ra mắt sản phẩm hay không. Vì vậy, sau khi đã biết kết quả kiểm định, chúng tôi kiểm tra xem mỗi ước lượng nằm cùng phía với tỷ lệ thật so với một ngưỡng ra mắt thường xuyên đến mức nào. Chúng tôi dùng các ngưỡng 30%, 40% và 50% với các trọng số đóng băng. Kiểm tra này nằm ngoài protocol. Chúng tôi cũng báo cáo hai quy tắc không dùng dữ liệu: ra mắt mọi sản phẩm, hoặc không ra mắt sản phẩm nào. Trong mười sản phẩm kiểm định, chín, tám và bốn sản phẩm có tỷ lệ thật cao hơn ba ngưỡng này, nên chỉ cần ra mắt tất cả đã đúng 90%, 80% và 40% số lần.

**Bảng 7. Không bộ ước lượng nào cho quyết định ra mắt tốt nhất ở mọi ngưỡng (tỷ lệ quyết định đúng, khám phá)**

| Ngưỡng | n | Trung bình mẫu | shrink_k | combo (H1) | Chỉ LLM | Ra mắt tất cả | Không ra mắt |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| 30% | 5 | 78.0% | 89.7% | 85.3% | 78.3% | 90.0% | 10.0% |
| 30% | 10 | 89.7% | 90.3% | 86.7% | 79.0% | 90.0% | 10.0% |
| 30% | 20 | 91.7% | 94.7% | 90.7% | 80.3% | 90.0% | 10.0% |
| 40% | 5 | 78.0% | 78.0% | 81.0% | 87.7% | 80.0% | 20.0% |
| 40% | 10 | 83.0% | 83.0% | 84.0% | 89.0% | 80.0% | 20.0% |
| 40% | 20 | 85.3% | 89.0% | 87.3% | 90.0% | 80.0% | 20.0% |
| 50% | 5 | 71.7% | 71.7% | 65.0% | 48.7% | 40.0% | 60.0% |
| 50% | 10 | 73.0% | 73.0% | 73.7% | 49.0% | 40.0% | 60.0% |
| 50% | 20 | 72.0% | 72.0% | 72.0% | 50.0% | 40.0% | 60.0% |

*Ghi chú.* Mỗi tỷ lệ tính trên 300 quyết định (10 sản phẩm × 30 mẫu). "Chỉ LLM" là tỷ lệ mua tổng hợp, không dùng câu trả lời thật. Ước lượng đúng bằng ngưỡng được tính là ra mắt. Nếu tính là không ra mắt, trung bình mẫu sẽ thấp hơn tối đa 12.3 điểm ở ngưỡng 30% và 40%, còn các tỷ lệ khác thay đổi tối đa 6.7 điểm. Script `tools/posthoc_decision_accuracy.py` tính bảng này từ các ước lượng kiểm định đã lưu.

Thứ hạng của các bộ ước lượng phụ thuộc vào ngưỡng. Ở ngưỡng 30% và 50%, shrink_k chính xác hơn nhiều so với chỉ dùng LLM. Ở ngưỡng 40%, chỉ dùng LLM lại chính xác nhất, với 87.7% so với 78.0% của shrink_k tại n = 5. Tuy nhiên, phải so con số này với mức 80% đạt được khi ra mắt tất cả. LLM khuyên ra mắt gần như mọi sản phẩm ở mọi ngưỡng. Sản phẩm duy nhất nó liên tục từ chối là Capri Sun variety pack, có tỷ lệ thật 35.3%. Từ chối như vậy là đúng ở ngưỡng 40% và 50% nhưng sai ở ngưỡng 30%. Mức hơn 7.7 điểm so với ra mắt tất cả còn nhỏ hơn trọng số của một sản phẩm (10 điểm).

Các kết quả này không cho thấy LLM giúp quyết định ra mắt tốt hơn. Với mười sản phẩm, các tỷ lệ phụ thuộc nhiều vào số sản phẩm có tỷ lệ thật nằm gần hoặc cao hơn mỗi ngưỡng. Chúng cũng coi ra mắt nhầm và bỏ lỡ một sản phẩm tốt là tốn kém như nhau, điều có thể không đúng với doanh nghiệp. Kiểm tra này ủng hộ cùng một cách làm như phân tích chính: đánh giá người trả lời tổng hợp so với một mốc đơn giản và công bằng, ở đây là một quy tắc không dùng dữ liệu.

## 7. Hạn chế
* **Một mô hình, một lời nhắc, hồ sơ thưa.** Kết quả áp dụng cho Qwen3-8B tắt suy luận, một phiên bản lời nhắc và 14 biến nhân khẩu học. Mô hình lớn hơn, persona phong phú hơn (như các bản sao số của Twin-2K-500) hay định dạng câu hỏi khác có thể cho kết quả khác.
* **Mười sản phẩm kiểm định, một tổng thể.** Các khoảng tin cậy của chúng tôi có điều kiện trên mười sản phẩm này và trên những người trong nhóm khung kiểm định. Cả mẫu lẫn nhóm chuẩn đều đến từ một panel trực tuyến ở Mỹ, và khách hàng của một doanh nghiệp cụ thể có thể khác. Kết quả theo sản phẩm chỉ mang tính mô tả, và chúng tôi không báo cáo khoảng tin cậy theo sản phẩm.
* **Thất bại kỹ thuật tại n = 3 và 50.** Chúng tôi không biết các nhánh LLM sẽ hoạt động thế nào ở các cỡ mẫu này nếu mọi hồ sơ đều hợp lệ.
* **Giá.** Chúng tôi rút giá tổng hợp đều trên lưới vì không xác nhận được giá hiển thị cho từng người thật. Phép kiểm tra gán lại trọng số đặt trước, áp dụng cho H1, không làm thay đổi kết luận nào. Đại lượng cần ước lượng lấy trung bình trên các mức giá ngẫu nhiên, nên kết quả của chúng tôi không mô tả nhu cầu tại một mức giá dự kiến.
* **Phép thử hẹp về học máy.** Mô hình H3 học từ mười sản phẩm phát triển và chỉ có một đặc trưng sản phẩm là giá thông thường. Một mô hình được huấn luyện trên nhiều sản phẩm hơn hẳn có thể cho kết quả tốt hơn.
* **Các phân tích khám phá bổ sung.** Chúng tôi thêm các phép t-test theo sản phẩm, chẩn đoán dự báo cho hồ sơ thật, phép so sánh với dev prior và kiểm tra quyết định ra mắt sau khi đã biết kết quả kiểm định.
* **Khoảng tin cậy có điều kiện và trọng số bằng nhau.** Khoảng tin cậy có điều kiện trên trọng số đóng băng, khung đã rút, mười sản phẩm và tỷ lệ chuẩn ước lượng. Chúng tôi cho các sản phẩm trọng số bằng nhau, dù cách này có thể không phản ánh ưu tiên thương mại của doanh nghiệp.
* **Trình tự các bước.** Chúng tôi đổi đối chứng chính từ trung bình mẫu sang co có tinh chỉnh trước mọi lần gọi Qwen3-8B. Lần chạy phát triển chính diễn ra trước khi đóng băng. Chúng tôi thêm các giả thuyết phụ sau khi xem kết quả phát triển (Mục 4.6).
* **Chưa có chuyên gia bên ngoài kiểm tra.** Chuyên gia bên ngoài chưa kiểm tra mã và kết quả, và bài viết chưa qua bình duyệt.
* **Ý định được nêu, không phải hành vi mua.** Biến kết quả là câu trả lời Có/Không mang tính giả định trong một khảo sát trực tuyến.
* **Khả năng mô hình đã thấy dữ liệu khi huấn luyện.** Mô hình có thể đã gặp mô tả về Twin-2K-500 hoặc các câu hỏi khảo sát tương tự khi huấn luyện. Với tập sản phẩm giữ lại và kết quả âm tính, khó có khả năng điều này tạo ra một mức cải thiện giả trong nghiên cứu này. Tác động có thể khác ở các mô hình khác.

## 8. Kết luận
Trên mười sản phẩm kiểm định với 5 đến 20 câu trả lời thật mỗi sản phẩm, các ước lượng tỷ lệ mua dùng người trả lời tổng hợp từ Qwen3-8B kém chính xác hơn các ước lượng từ phép co về một nửa được tinh chỉnh ngang bằng. Điều này đúng ở mọi ô hợp lệ kỹ thuật, dù chúng tôi dùng tỷ lệ tổng hợp làm đích co hay trước đó hiệu chỉnh nó theo độ lệch ở giai đoạn phát triển. Phép hiệu chỉnh lấy cảm hứng từ PPI chỉ nhận trọng số dương ở một ô hợp lệ (n = 10), và ở đó nó không tốt hơn trung bình mẫu. Co về tỷ lệ tổng hợp có tốt hơn trung bình mẫu thô, nhưng một hằng số 0.5 với cùng trọng số cho kết quả tốt hơn nó tại n = 5 và không phân biệt được với nó tại n = 10 và 20. Prior XGBoost, được huấn luyện trên mười sản phẩm với nhân khẩu học và giá thông thường, cũng không cải thiện ước lượng.

Trong các ô hợp lệ kỹ thuật, người trả lời tổng hợp phóng đại ý định mua 36 đến 38 điểm phần trăm và xếp hạng sản phẩm chỉ ở mức trung bình. Phần lớn mức cải thiện bề ngoài so với trung bình mẫu thô đến từ chính phép co. Các tuyên bố rằng người trả lời tổng hợp cải thiện ước lượng mẫu nhỏ nên được kiểm định so với một baseline thống kê được tinh chỉnh ngang bằng, trên các sản phẩm giữ lại.

## Tuyên bố
**Dữ liệu và mã.** Twin-2K-500 có trên Hugging Face (LLM-Digital-Twin/Twin-2K-500, phiên bản f883165a). Qwen/Qwen3-8B có tại commit b968826d. Mã và kết quả tổng hợp có tại https://github.com/Truong-Manh-Nguyen/twin2k-synthetic-respondents. Protocol đã đóng băng không nằm trong kho mã. Tác giả lưu giữ và cung cấp khi được yêu cầu. Mã được phát hành theo giấy phép MIT. Chúng tôi không phân phối lại các tệp ở cấp cá nhân người tham gia.

**Đạo đức nghiên cứu.** Đây là phân tích thứ cấp trên một bộ dữ liệu công khai đã ẩn danh; chúng tôi không thu thập dữ liệu mới từ người.

**Sử dụng công cụ AI.** Tác giả quyết định câu hỏi nghiên cứu, thiết kế và cách diễn giải, chỉ đạo công việc và phê duyệt từng giai đoạn của nghiên cứu. Các công cụ AI tạo sinh hỗ trợ ở mọi giai đoạn theo chỉ đạo của tác giả. *Đối tượng nghiên cứu:* Qwen3-8B sinh ra các hồ sơ nhân khẩu học và câu trả lời mua tổng hợp được đánh giá ở đây. Nó cũng dự đoán câu trả lời mua cho hồ sơ của những người tham gia thật, được dùng trong nhánh PPI và các chẩn đoán dự báo. *Mã và phân tích:* Claude Code (Anthropic) viết và kiểm thử mã, chạy các kiểm tra CPU nêu ở Bảng 2 và các phân tích trên tài khoản Colab của tác giả, và tính các kiểm tra khám phá bổ sung. ChatGPT (OpenAI) chạy các lần kiểm tra dữ liệu bằng CPU trước đó. *Viết:* tác giả chuẩn bị bản thảo với sự hỗ trợ của AI. Claude Code soạn và chỉnh sửa văn bản theo chỉ dẫn và nhận xét của tác giả, dịch sang tiếng Việt và kiểm tra các nguồn được trích dẫn. ChatGPT đề xuất chỉnh sửa ngôn ngữ. ChatGPT và Gemini (Google) cũng được dùng để kiểm tra mã, kết quả và văn bản. *Trách nhiệm:* tác giả đưa ra quyết định cuối cùng về nội dung và chịu trách nhiệm hoàn toàn về nghiên cứu và bản thảo. Không công cụ AI nào là tác giả.

**Tài trợ.** Nghiên cứu này không nhận tài trợ.

**Tính độc lập.** Nghiên cứu được thực hiện độc lập và không đại diện cho quan điểm của Đại học Pisa.

**Xung đột lợi ích.** Tác giả không có xung đột lợi ích.

## Tài liệu tham khảo
*(Giữ nguyên theo bản tiếng Anh.)*
Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I., & Zrnic, T. (2023). Prediction-powered inference. *Science, 382*(6671), 669–674. https://doi.org/10.1126/science.adi6000

Argyle, L. P., Busby, E. C., Fulda, N., Gubler, J. R., Rytting, C., & Wingate, D. (2023). Out of one, many: Using language models to simulate human samples. *Political Analysis, 31*(3), 337–351. https://doi.org/10.1017/pan.2023.2

Bisbee, J., Clinton, J. D., Dorff, C., Kenkel, B., & Larson, J. M. (2024). Synthetic replacements for human survey data? The perils of large language models. *Political Analysis, 32*(4), 401–416. https://doi.org/10.1017/pan.2024.5

Brand, J., Israeli, A., & Ngwe, D. (2023). *Using GPT for market research* (Harvard Business School Working Paper No. 23-062; later revised as *Using LLMs for market research*). https://doi.org/10.2139/ssrn.4395751

Broska, D., Howes, M., & van Loon, A. (2025). The mixed subjects design: Treating large language models as potentially informative observations. *Sociological Methods & Research, 54*(3), 1074–1109. https://doi.org/10.1177/00491241251326865

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794). https://doi.org/10.1145/2939672.2939785

Efron, B., & Morris, C. (1975). Data analysis using Stein's estimator and its generalizations. *Journal of the American Statistical Association, 70*(350), 311–319. https://doi.org/10.1080/01621459.1975.10479864

Gui, G., & Toubia, O. (2023). *The challenge of using LLMs to simulate human behavior: A causal inference perspective* (arXiv:2312.15524). arXiv.

Kim, H. (2026). *Partial pooling beats synthetic respondents as estimators, not as covariates: A preregistered small-sample tournament* (arXiv:2611.14526). arXiv.

Krsteski, S., Russo, G., Chang, S., West, R., & Gligorić, K. (2026). Valid survey simulations with limited human data: The roles of prompting, fine-tuning, and rectification. In *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)* (pp. 10887–10906). https://doi.org/10.18653/v1/2026.acl-long.498 (arXiv:2510.11408)

Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). Efficient memory management for large language model serving with PagedAttention. In *Proceedings of the 29th Symposium on Operating Systems Principles* (pp. 611–626). https://doi.org/10.1145/3600006.3613165

Li, S., & Ignatiadis, N. (2025). Prediction-powered adaptive shrinkage estimation. In *Proceedings of the 42nd International Conference on Machine Learning* (PMLR 267, pp. 34836–34875). arXiv:2502.14166.

Maier, B. F., Aslak, U., Fiaschi, L., Rismal, N., Fletcher, K., Luhmann, C. C., Dow, R., Pappas, K., & Wiecki, T. V. (2025). *LLMs reproduce human purchase intent via semantic similarity elicitation of Likert ratings* (arXiv:2510.08338). arXiv.

OECD. (2019). *OECD SME and entrepreneurship outlook 2019*. OECD Publishing. https://doi.org/10.1787/34907e9c-en

Peng, T., Brucks, M., Gui, G., Merlau, D. J., Fan, G. J., Ben Sliman, M., Johnson, E. J., Althenayyan, A., Bellezza, S., Donati, D., Fong, H., Friedman, E., Guevara, A., Hussein, M., Jerath, K., Kogut, B., Kumar, A., Lane, K., Li, H., . . . Toubia, O. (2026). Digital twins are funhouse mirrors: Five systematic distortions. *Science Advances, 12*(36), eaeh8260. https://doi.org/10.1126/sciadv.aeh8260 (arXiv:2509.19088)

Rennard, V., & Xypolopoulos, C. (2026). *Synthetic identities as demographic priors: Anchoring digital twins to estimate subgroup opinion* (arXiv:2612.13424). arXiv.

Reusens, M., Goethals, S., Dens, N., & Martens, D. (2026). *Agentic demand curves: When large language models become consumers* (arXiv:2612.11150). arXiv.

Sarstedt, M., Adler, S. J., Rau, L., & Schmitt, B. (2024). Using large language models to generate silicon samples in consumer and marketing research: Challenges, opportunities, and guidelines. *Psychology & Marketing, 41*(6), 1254–1270. https://doi.org/10.1002/mar.21982

Toubia, O., Gui, G. Z., Peng, T., Merlau, D. J., Li, A., & Chen, H. (2025). Twin-2K-500: A data set for building digital twins of over 2,000 people based on their answers to over 500 questions. *Marketing Science, 44*(6), 1446–1455. https://doi.org/10.1287/mksc.2025.0262 (arXiv:2505.17479)

Venkatesan, V. S., & Soutar, G. N. (2001). Market research in Australian SMEs: An empirical study. *Small Enterprise Research, 9*(2), 17–31. https://doi.org/10.5172/ser.9.2.17

Wang, A., Morgenstern, J., & Dickerson, J. P. (2025). Large language models that replace human participants can harmfully misportray and flatten identity groups. *Nature Machine Intelligence, 7*(3), 400–411. https://doi.org/10.1038/s42256-025-00986-z

Wang, M., Zhang, D. J., & Zhang, H. (2026). Large language models for market research: A data-augmentation approach. *Marketing Science, 45*(4), 728–751. https://doi.org/10.1287/mksc.2025.0009

Yang, A., Li, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Gao, C., Huang, C., Lv, C., Zheng, C., Liu, D., Zhou, F., Huang, F., Hu, F., Ge, H., Wei, H., Lin, H., Tang, J., . . . Qiu, Z. (2025). *Qwen3 technical report* (arXiv:2505.09388). arXiv.

Ye, Z., & Yoganarasimhan, H. (2026). *Rectification difficulty and optimal sample allocation in LLM-augmented surveys* (arXiv:2604.17267). arXiv.


## Phụ lục A. Các điểm lệch so với kế hoạch ban đầu
1. Chúng tôi giảm kích thước batch của pilot từ 8 xuống 4 sau khi hết bộ nhớ GPU, và chạy lại pilot từ checkpoint trống.
2. Sau pilot, chúng tôi chuyển engine suy luận từ Hugging Face transformers sang vLLM để giảm chi phí, giữ nguyên commit mô hình, độ chính xác, lời nhắc, tham số lấy mẫu và giới hạn token. Hai engine không cho đầu ra giống hệt từng bit. Trên 120 lời nhắc quyết định giống nhau, P(Yes) trung bình là 0.569 với vLLM và 0.564 với transformers. Chênh lệch tuyệt đối trung bình theo từng lời nhắc là 0.009, lớn nhất 0.185. Chúng tôi không điều tra nguyên nhân của chênh lệch lớn nhất và không so sánh văn bản hồ sơ giữa hai engine. Một lần chạy vLLM lặp lại với cùng seed tái tạo chính xác 87 trên 100 hồ sơ. Vì các lần chạy lặp lại không cho đầu ra giống hệt từng bit, đầu ra đã lưu là bản ghi của phân tích.
3. Trước mọi lần gọi Qwen3-8B, chúng tôi tham số hóa lại trọng số combo thành số người trả lời hiệu dụng w trên lưới của shrink_k (protocol v1.5). Lưới λ ban đầu được giữ làm phân tích độ nhạy.
4. Theo chỉ thị của tác giả, lần chạy phát triển chính bắt đầu trước khi đóng băng chính thức.
5. Chúng tôi thêm H2a, H2b và H3 sau khi xem kết quả phát triển (protocol v1.7). Các giả thuyết này chỉ mang tính khẳng định trên dữ liệu kiểm định.
6. Ở protocol v1.5, chúng tôi thay đối chứng chính ban đầu (trung bình mẫu thô) bằng co về 0.5 có tinh chỉnh. Chúng tôi thay đổi sau khi xem các baseline phát triển không dùng LLM và trước mọi lần gọi Qwen3-8B.
7. Ô phát triển tại n = 50 không đạt giới hạn hợp lệ (27.6% hồ sơ không hợp lệ). Dù vậy, chúng tôi vẫn tinh chỉnh và đóng băng trọng số của nó theo cùng quy tắc.
8. Chúng tôi đóng băng protocol bằng một bản ghi hash riêng tư, không đăng ký công khai.
9. Lần chạy kiểm định có một thất bại kỹ thuật tại n = 3 (một mẫu không có hồ sơ hợp lệ). Thất bại này không xảy ra ở giai đoạn phát triển.

## Phụ lục B. Trọng số đóng băng
| Nhánh | Tham số | n = 3 | 5 | 10 | 20 | 50 |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| shrink_k (đối chứng) | k | 5 | 5 | 5 | 10 | 5 |
| combo (H1) | w | 1 | 1 | 1 | 1 | 0 |
| Hiệu chỉnh (H2a) | w | 2 | 5 | 5 | 5 | 5 |
| Hiệu chỉnh (H2a) | b_n | 0.332 | 0.413 | 0.401 | 0.399 | 0.441 |
| PPI (H2b) | λ | 0.1 | 0 | 0.05 | 0 | 0 |
| Prior XGBoost (H3) | k | 10 | 10 | 10 | 10 | 10 |
| Prior logistic (mô tả) | k | 10 | 10 | 10 | 10 | 10 |
| Dev prior (đối chứng H3) | k | 5 | 5 | 5 | 5 | 5 |

*Ghi chú.* Chúng tôi ghi các giá trị này vào dev_tuning_v17.json (SHA-256 6982b12a…c827) trước khi đọc kết quả kiểm định. Tác giả lưu protocol đã đóng băng (v1.7, SHA-256 34056a14…) cùng các bản ghi đóng băng, phê duyệt và mở khóa.

## Phụ lục C. H1 theo sản phẩm (Δ × 1000; âm = combo kém hơn)
| Sản phẩm (dòng A4) | Tỷ lệ thật | n = 3 | 5 | 10 | 20 | 50 |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| Capri Sun (1) | 0.353 | −34.6 | −24.5 | −12.5 | −9.3 | −1.9 |
| Doritos (8) | 0.417 | −52.8 | −32.5 | −9.8 | −4.9 | −1.0 |
| Xúc xích bò (22) | 0.495 | −36.4 | −34.3 | −8.8 | −5.8 | −0.7 |
| Thịt xông khói (23) | 0.443 | −35.2 | −26.8 | −6.7 | −7.6 | −0.7 |
| Gà fajita (24) | 0.503 | −55.5 | −35.4 | −12.9 | −5.4 | −0.9 |
| Bơ (25) | 0.531 | −32.3 | −21.2 | −10.6 | −4.3 | −0.9 |
| Trứng (30) | 0.827 | +22.0 | +15.0 | +9.0 | +15.3 | +1.7 |
| Bud Light (33) | 0.189 | −1.1 | −0.5 | +1.5 | +3.0 | −0.7 |
| Nước giặt (34) | 0.654 | −34.0 | −28.2 | −2.5 | +0.3 | +0.2 |
| Tylenol (39) | 0.499 | −47.4 | −12.7 | −11.5 | −4.7 | −0.9 |

*Ghi chú.* Tại n = 50, combo bằng trung bình mẫu (w = 0).

## Phụ lục D. Các đầu ra trong protocol và nơi báo cáo
| Đầu ra được nêu trong protocol | Tình trạng | Vị trí |
| ----- | ----- | ----- |
| H1 đến H3 theo quy tắc quyết định | Đã báo cáo | Bảng 4 |
| Giới hạn hợp lệ theo từng n | Đã báo cáo | Bảng 3 |
| So sánh với trung bình mẫu cho mọi nhánh | Đã báo cáo | Mục 5.2, Bảng 5 |
| Hằng số 0.5 với trọng số của combo | Đã báo cáo kèm khoảng tin cậy | Mục 5.2 |
| shrink_k có tinh chỉnh so với prior XGBoost và dev prior | Đã báo cáo | Mục 5.3, Bảng 5 |
| Độ lệch mức, tương quan hạng, RMSE, minh họa v/x², hiệp phương sai | Đã báo cáo | Mục 5.4 |
| Kết quả theo sản phẩm và khoảng loại-một-sản-phẩm | Đã báo cáo | Mục 5.5, Phụ lục C |
| Thành phần phương sai (hai lần sinh mỗi mẫu) | Đã báo cáo | Mục 5.4 |
| Kiểm tra giả định giá cho trọng số chính | Đã báo cáo (0 trên 10 bị gắn cờ) | Mục 5.4 |
| Lưới λ ban đầu cho combo (trọng số λ·K_valid) | Đã báo cáo, mô tả | Bảng D1 |
| Hiệu chỉnh tổng hợp (λ = 1), có và không cắt, kèm tỷ lệ bị cắt | Đã báo cáo, mô tả | Bảng D1 |
| Đối chứng kỹ thuật (bootstrap lên 100 dòng, bộ sinh hậu nghiệm Beta) | Chưa báo cáo: bảng cấp dòng không được lưu trong đầu ra lưu trữ; kết quả mang tính tất định và có thể tạo lại từ mã | — |
| Độ đa dạng hồ sơ (entropy, mức trùng theo cặp, số hồ sơ khác nhau) | Đã báo cáo, mô tả, từ chẩn đoán kiểm định đã lưu | Mục 5.4 |
| Khoảng cách thiết kế giá (biến phân toàn phần S-price-0) | Đã báo cáo | Mục 5.4 |
| Kết quả theo sản phẩm cho H2a, H2b và H3 | Số đếm trong Bảng 4; sai số theo sản phẩm của mọi nhánh trong tệp lưu trữ test_per_product.csv | Bảng 4, kho mã |
| Sai số chuẩn trong từng sản phẩm của Δ theo sản phẩm | Chưa báo cáo; trung bình theo sản phẩm chỉ mang tính mô tả | Phụ lục C |
| Nhánh dev prior cũ (chỉ khung phát triển, k = 10) | Được thay bằng dev prior cân bằng thông tin của H3 | Mục 4.3 |

*Ghi chú.* Bốn nhóm kết quả không được nêu trong protocol và được thêm sau khi đã biết kết quả kiểm định: các phép t-test theo sản phẩm (Mục 5.5), chẩn đoán dự báo cho hồ sơ thật (Mục 5.4), phép so sánh các nhánh LLM với dev prior (Mục 6.2) và kiểm tra quyết định ra mắt (Mục 6.7). Script `tools/posthoc_product_checks.py` tính ba nhóm đầu từ kết quả theo sản phẩm đã lưu, còn `tools/posthoc_decision_accuracy.py` tính nhóm thứ tư từ các ước lượng kiểm định đã lưu.

**Bảng D1. MSE kiểm định của combo theo lưới λ ban đầu và của phép hiệu chỉnh tổng hợp (mô tả, từ các ước lượng kiểm định đã lưu)**

| Nhánh | n = 3 | 5 | 10 | 20 | 50 |
| ----- | ----- | ----- | ----- | ----- | ----- |
| Chỉ trung bình tổng hợp d̄ | .1760 | .2067 | .2013 | .2080 | .2115 |
| combo, λ = 0 (trung bình mẫu) | .0784 | .0453 | .0214 | .0125 | .0045 |
| combo, λ = 0.05 | .0711 | .0552 | .0287 | .0128 | .0047 |
| combo, λ = 0.1 | .0974 | .0847 | .0489 | .0219 | .0069 |
| combo, λ = 0.25 | .1313 | .1318 | .0942 | .0548 | .0187 |
| combo, λ = 0.5 | .1487 | .1610 | .1308 | .0941 | .0418 |
| combo, λ = 1 | .1591 | .1808 | .1596 | .1339 | .0787 |
| Hiệu chỉnh tổng hợp, λ = 1, cắt về [0, 1] | .1084 | .1133 | .0902 | .0775 | .0673 |
| Hiệu chỉnh tổng hợp, λ = 1, không cắt | .1710 | .1665 | .1065 | .0804 | .0686 |
| Tỷ lệ ước lượng bị cắt | 19.3% | 17.0% | 10.3% | 5.0% | 3.3% |

*Ghi chú.* Với lưới ban đầu, trọng số tổng hợp tăng theo số hồ sơ hợp lệ (khoảng 79 đến 86 trên 100). Vì vậy, ngay cả tại λ = 0.05, trung bình tổng hợp cũng nhận trọng số của vài người trả lời. Chỉ λ = 0.05 tại n = 3 có ước lượng điểm sai số thấp hơn trung bình mẫu. Chúng tôi tính các giá trị này sau khi đã biết kết quả kiểm định, từ `test_main_llm_estimates.csv` trong đầu ra kiểm định đã lưu; chúng không thuộc đầu ra phân tích đóng băng. Tại n = 3, một mẫu không có hồ sơ tổng hợp hợp lệ. Với mẫu đó, các dòng combo theo lưới λ dùng phương án dự phòng là trung bình mẫu như đã định trước. Các dòng d̄ và hiệu chỉnh tổng hợp không có giá trị cho mẫu đó, nên chúng tôi tính ba dòng này trên 29 mẫu còn lại (290 trên 300 dòng sản phẩm tại n = 3, đủ 300 dòng ở các n khác). Tỷ lệ bị cắt dùng cùng các dòng đó làm mẫu số (56 trên 290 tại n = 3).
