# ADR-009 · Bounded exploration, 7 proxy drift và đối soát Chronon

**PR-17 · WAVE_15, cập nhật PR-18 · WAVE_17** · Phạm vi áp dụng là release dùng DualONNX v1.2.0 và Shadow TriONNX v2.2.0. Giữ `HOLD_MODEL_PROMOTION`. Không thay đổi hợp đồng, trọng số hoặc ngưỡng của mô hình.

## Quyết định và phạm vi rủi ro

Chặn tất định làm mất nhãn của một số giao dịch. Để quan sát một phần nhóm này, [bộ phân bổ](../../../backend/app/services/exploration.py) chỉ có thể đổi một quyết định `BLOCK` do model đưa ra thành `REVIEW`. Mọi quyết định từ rule đều được giữ nguyên. Không có đường đi thẳng từ `BLOCK` sang `APPROVE`.

| Điều kiện | Quyết định phục vụ | Xác suất hành động đã ghi | Nguồn case nếu có |
| --- | --- | ---: | --- |
| Tắt exploration, có rule, không phải model BLOCK hoặc vượt trần | Giữ nguyên | 1 | policy |
| Đủ điều kiện, u < r | REVIEW | r | exploration |
| Đủ điều kiện, u ≥ r | BLOCK | 1 − r | policy |

`Settings` mặc định tắt, trần cứng 5% và 150 USD. Release đặt r = 0,03. Giữ `FRAUD_EXPLORATION_SALT` bí mật, ổn định giữa các worker, độc lập với admin token. Tính u bằng 8 byte đầu HMAC-SHA256 của `external_tx_id` theo big-endian chia cho 2^64. Khi thay salt hoặc tỷ lệ, đặt phiên bản chính sách mới để tách cohort. Theo dõi độ sâu hàng đợi và tỷ lệ chuyển REVIEW. Giới hạn theo từng giao dịch chưa đặt trần tổng tổn thất theo ngày.

### Ghi nhận và phát sự kiện

1. Áp dụng [migration 0008](../../../backend/alembic/versions/0008_exploration_propensity.py) trước writer mới. Backfill từ `decision`. Trigger chỉ điền `raw_decision` khi writer cũ bỏ trống cột này. Dự trù khóa và chi phí backfill khi có dữ liệu thật.
   Áp dụng tiếp [migration 0009](../../../backend/alembic/versions/0009_outbox_isolated_columns.py) trước khi thay backend và relay. Trigger chuyển `_traceparent` và `_chronon_snapshot` từ payload cũ sang cột riêng trong lúc backfill và khi writer PR-17 còn hoạt động.
2. [TX1](../../../backend/app/services/scoring_service.py) ghi giao dịch, dự đoán, propensity, nguồn case và outbox trong cùng câu lệnh ghi. Chỉ bên thắng idempotency cập nhật counter và enqueue Shadow. Replay lấy các trường HTTP công khai của lần ghi trước.
3. Cột `scoring_outbox.chronon_snapshot` chứa hash, timestamp, card, amount và vector float32 16 cột trước khi chiếu 12 cột cho Champion. Có thể tắt bằng `chronon_snapshot_enabled`. Không thêm lượt SQL. Hạn chế truy cập và thời gian lưu outbox vì snapshot chứa định danh.
4. [Relay](../../../backend/app/workers/outbox_relay.py) loại khóa có tiền tố `_` ở mọi cấp của JSON. Relay đọc cột `traceparent` rồi truyền trace hợp lệ qua header Kafka. Hai bộ lọc replay và publish v2.2.1 chỉ cần loại `_policy` và `_shadow` để lấy đúng dữ liệu công khai. Key vẫn là `card_uid`, `event_id` vẫn là `transaction_id`.
5. [Shadow runner](../../../backend/app/services/shadow_runner.py) cập nhật metric sau khi lưu cặp. So sánh hành động trước exploration với Shadow áp dụng cùng ngữ cảnh rule và queue. BLOCK/BLOCK vẫn là đồng thuận khi khách nhận REVIEW. Tỷ lệ tính từ tổng số cặp và tổng bất đồng trên các worker. Theo dõi thêm lỗi và số cặp thiếu vì tỷ lệ loại trừ dự đoán Shadow thất bại.

Để ngừng thăm dò, đặt `FRAUD_EXPLORATION_RATE=0.0` và tạo lại backend đồng bộ trên cả ba worker. Smoke kiểm tra cùng loại ứng viên HMAC vẫn là BLOCK, propensity bằng 1 và retry giữ nguyên kết quả. Giữ nguyên salt bắt buộc của Compose và các cột lịch sử. Khi cần rollback code, dừng writer mới trước. Giữ schema mở rộng khi quay lại ứng dụng v2.2.1. Downgrade 0009 xóa cả hai cột và mất metadata tương ứng. Tránh downgrade 0008 khi còn cần dữ liệu propensity cho kiểm toán.

## Đánh giá phản thực

[Module OPE](../../../ml/src/counterfactual_ope.py) nhận tổn thất đã quan sát, policy đích xác định và dự đoán loss ngoài fold. Quy ước loss thấp hơn là tốt hơn. [Doubly robust](https://www.microsoft.com/en-us/research/publication/doubly-robust-policy-evaluation-and-learning-2/) lấy trung bình `m(x,π) + I(a=π) × (loss − m(x,a)) / p(a|x)`. Mỗi hành động đích cần có quan sát với propensity dương trong cohort. OPE từ chối APPROVE nếu cohort chỉ có BLOCK và REVIEW. Vẫn cần kiểm tra overlap theo đặc trưng, tính nhất quán và nhiễu. Xác suất nhận REVIEW khác xác suất nhãn đã trưởng thành. Cần xử lý riêng việc thiếu nhãn, chọn mẫu và thời điểm quan sát. Không suy rộng sang hard deny, số tiền trên trần hoặc hành động chưa từng thử. Không áp sàn IPS cũ 0,05 cho DR ở r = 0,03.

mSPRT đọc `raw_decision` trước exploration để tính chênh lệch loss. Trong test 2.000 cặp BLOCK/BLOCK với 60 lượt REVIEW do exploration, mức tiết kiệm trung bình bằng 0 và kết luận là `KEEP_CHAMPION`.

Với 16 quan sát tổng hợp, DR trả 10 khi chỉ một trong hai thành phần đúng. IPS trả 5 trong trường hợp propensity sai. Khi cả hai đúng, phương sai đóng góp từng hàng là 8,5333 với DR và 341,3333 với IPS. [CUPED](https://www.microsoft.com/en-us/research/articles/deep-dive-into-variance-reduction/) dùng hiệp biến trước can thiệp, θ = Cov(Y,X)/Var(X). Ví dụ θ = 1, ρ² = 0,8 cho phương sai 5,3333 → 1,0667. Giữ nguyên mẫu khi X hằng hoặc hiệu chỉnh làm tăng phương sai trong mẫu. Các phép thử này không đo tiết kiệm thực tế.

| Thuộc tính | GST theo nhóm, Lan–DeMets O’Brien–Fleming | [mSPRT hiện có](../../../ml/src/shadow_msprt.py) |
| --- | --- | --- |
| Lịch | Chốt N tối đa và các lần xem trước khi chạy | Cập nhật từng cặp có nhãn, mặc định ít nhất 50 |
| Thống kê | Hai phía, Z chuẩn với mức thông tin t = n/N | Một phía, mixture cho chênh lệch loss có chặn |
| α = 0,05 | Tích phân xác suất chưa vượt biên ở các lần trước | So log-ratio với log(20), yêu cầu cận dưới dương |
| Diễn giải | Ví dụ N = 100, các lần xem dưới đây | Không cần N tối đa, báo cáo riêng |

| n | α tích lũy | Biên tuyệt đối Z |
| ---: | ---: | ---: |
| 25 | 0,0000885754 | 3,919928 |
| 50 | 0,005574597 | 2,773953 |
| 75 | 0,023625121 | 2,298243 |
| 100 | 0,050000000 | 2,042638 |

[Alpha spending](https://keaven.github.io/gsd-tech-manual/spendfn.html) dùng `2Φ(−z(1−α/2)/√t)`. Ví dụ giả thiết thông tin tỷ lệ với số cặp độc lập. Khi giao dịch cùng thẻ phụ thuộc nhau cần thiết kế lại đơn vị phân tích. Chọn trước phương pháp cho quyết định chính. Chấp nhận bất kỳ một trong hai kiểm định dương tính sẽ không giữ được ngân sách lỗi chung 5%.

## Vòng đối soát và giới hạn bằng chứng

[Chronon](../../../ml/src/chronon_consistency.py) đọc `SNAPSHOT_QUERY` trên tập giao dịch đầy đủ từ cold start. Truyền các JSON object theo hàng vào `compare_snapshots`. Hàm kiểm tra danh tính, hash và thứ tự cột, mã hóa lại các trường gốc, tính lịch sử DuckDB theo [t−W, t) và so từng cột. Khi bất kỳ max_abs_diff nào ≥ 1e−6, điều tra lịch sử thiếu, sự kiện tới trễ, thứ tự encoder và Redis degraded trước khi kết luận có skew. Không dùng một mẫu outbox cắt ngẫu nhiên làm lịch sử.

Chạy `python scripts/verify_platform.py` sau khi build hai image. Script tạo project riêng và thử cả đường REVIEW lẫn miễn trừ hard rule với ID được chọn chủ đích. Dùng 5.000 ID tổng hợp trong pytest để đo tỷ lệ. Xem [7 proxy và dữ liệu còn thiếu](../../04-ml-reports/drift-report.md) và [28 tiêu chí](../../04-ml-reports/ml-test-score-v3.md). Hai công cụ offline cần được chạy định kỳ với quyền đọc phù hợp nếu đưa vào vận hành.

PR-18 đối soát trực tiếp từ cột riêng trên 4 giao dịch × 16 đặc trưng. `max_abs_diff = 0.0`, snapshot lớn nhất 284 byte. Trace khớp giữa HTTP, TX1, Kafka và consumer. Đây là smoke trên dữ liệu tổng hợp.

### Hiệu năng trên máy kiểm thử của PR-17

Một lượt tải chuẩn với WAL trên đĩa, fsync và synchronous commit bật. Mỗi mức gồm 20 warmup và 150 request đo. Lượt profile tách riêng để kiểm tra TX1. Số so sánh lấy từ [ba lần PR-16](../../03-performance/latency-benchmark-report.md).

| c | Median PR-16 (RPS) | PR-17 (RPS) | Δ | p95 PR-17 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 284,828 | 282,932 | −0,67% | 108,399 |
| 50 | 281,782 | 274,697 | −2,51% | 253,079 |

Cả hai mức nằm trong khoảng PR-16, nhưng thấp hơn median. Một lượt không xác định được ảnh hưởng riêng của snapshot. Chưa xác nhận mục tiêu không hồi quy RPS. Có đủ 340 transaction, projection và shadow, 0 lỗi, 0 degraded, 0 trùng. Profile ghi nhận một write scope, TX2 = 0 ms. Trên host ASGI, p95 cao nhất trong ba lượt APPROVE, REVIEW và BLOCK lần lượt là 28,250 / 25,617 / 25,303 ms.

### Kết quả kiểm chứng PR-18

Trên cấu hình release mặc định, [ba lượt Disk-WAL](../../03-performance/latency-benchmark-report.md) cho trung vị 259,550 RPS thành công ở c=25 (−8,87% so với PR-16) và 291,022 ở c=50 (+3,28%). Admission từ chối 56/450 request đo ở c=50. Cả ba lượt trả exit 1. Chưa đạt tiêu chí không hồi quy. Các thay đổi đồng thời ở admission, projection và lưu snapshot không cho phép quy toàn bộ chênh lệch cho một thành phần.
