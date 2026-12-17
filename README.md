# Fintech Fraud Shield

[1. Tổng quan](#1-kết-luận-và-chỉ-số-của-bản-phát-hành) · [2. Chi phí](#2-bài-toán-ra-quyết-định-theo-chi-phí) · [3. Dữ liệu](#3-dữ-liệu-kiểm-định-theo-thời-gian-và-phòng-ngừa-rò-rỉ) · [4. Mô hình](#4-mô-hình-calibration-và-quyết-định-giữ-champion) · [5. Kiến trúc](#5-kiến-trúc-phục-vụ-giao-dịch-của-v300) · [6. Giám sát](#6-giám-sát-vòng-kín-và-đánh-giá-chính-sách-phản-thực) · [7. Kiểm chứng](#7-kiểm-chứng-hiệu-năng-và-mức-độ-sẵn-sàng-của-hệ-thống-ml) · [8. Tái lập](#8-cấu-trúc-kho-mã-và-hướng-dẫn-tái-lập) · [9. Giới hạn](#9-giới-hạn-threat-model-và-hướng-phát-triển)
## 1. Kết luận và chỉ số của bản phát hành

Fintech Fraud Shield `v3.0.0` (`4e8cb3b`) chấm điểm giao dịch với ACID single-TX, đạt p95 `REVIEW` cao nhất 27,284 ms trên ASGI host và tách xử lý sự kiện sang slim worker 119,5 MB.
Ở `c=50`, từ mốc 84,377 RPS khi v1.2.0 chạy một worker và bão hòa kết nối DB, hệ thống đạt trung vị 291,022 RPS thành công với ba worker, đồng thời hỗ trợ bounded exploration và đối soát Chronon với `max_abs_diff = 0.0` trên mẫu thử.

Champion vẫn là `v1.2.0` vì cả ba ứng viên đều làm tăng tổn thất mô phỏng. [Waiver hiệu năng](CHANGELOG.md) ghi nhận 56/450 phản hồi HTTP 503 tại `c=50` và goodput giảm 8,87% tại `c=25` so với PR-16.

| Hạng mục | Kết quả đã ghi nhận | Tầng bằng chứng |
| --- | --- | --- |
| [Mô hình phục vụ](backend/app/ml/release.json) | Champion `v1.2.0`, Shadow `v2.2.0`, `HOLD_MODEL_PROMOTION` | `L2_TEST_PROOF` |
| Độ trễ `REVIEW` trên ASGI host | p95 cao nhất 27,284 ms, mục tiêu dưới 32 ms | `L1_RUNTIME` |
| Image của worker xử lý sự kiện | 119.535.588 byte, xấp xỉ 119,5 MB | `L1_RUNTIME` |
| Disk-WAL tại `c=50` | Trung vị 291,022 yêu cầu HTTP 200 mỗi giây, 56/450 yêu cầu nhận HTTP 503 | `L1_RUNTIME` |
| [Kiểm thử hồi quy](CHANGELOG.md) | 207/207 đạt, 0 cảnh báo | `L2_TEST_PROOF` |
| [Google ML Test Score](docs/04-ml-reports/ml-test-score-v3.md) | Automated Readiness 3,0/7,0 | `L2_TEST_PROOF` |
| Phạm vi kiểm toán WAVE_16 | Đã xử lý 11/11 phát hiện, còn 0 P0, 0 P1 và 0 P2 | `L2_TEST_PROOF` |

**Cách đọc bằng chứng.** `L1_RUNTIME` là kết quả [đo trực tiếp trên môi trường kiểm thử](docs/03-performance/latency-benchmark-report.md).
`L2_TEST_PROOF` là bằng chứng từ kiểm thử, đối chiếu mã và hồ sơ đánh giá đã lưu.
`NOT_VERIFIED` đánh dấu những kết luận còn thiếu quan sát thực tế, đặc biệt là hiệu quả tài chính sau khi có nhãn chargeback.

### Các mốc phát hành và phiên bản mô hình

[Phiên bản nền tảng](CHANGELOG.md) và phiên bản Champion thay đổi độc lập.
Một bản phát hành có thể cải thiện năng lực phục vụ trong khi mô hình ra quyết định vẫn giữ nguyên.

| Tag nền tảng | Champion | Quyết định với ứng viên | Thay đổi chính |
| --- | --- | --- | --- |
| `v1.2.0` | v1.2.0 | Đưa DualONNX vào phục vụ | Kết hợp hai mô hình cây và giải thích bằng TreeSHAP |
| `v2.0.0` | v1.2.0 | v2.0.0 · `HOLD_MODEL_PROMOTION` | Mở rộng lịch sử thực thể, chạy nhiều worker |
| `v2.1.0` | v1.2.0 | v2.1.0 · `HOLD_MODEL_PROMOTION` | Giữ khóa theo thẻ, bỏ khóa chung theo thiết bị và email |
| `v2.2.0` / `v2.2.1` | v1.2.0 | v2.2.0 · `HOLD_MODEL_PROMOTION` | Chiếu 16 cột về 12 cho Champion, bổ sung xác thực API quy tắc |
| `v3.0.0` | v1.2.0 | Giữ v2.2.0 ở shadow mode | Ghi single-TX, bổ sung bounded exploration và đối soát Chronon |
## 2. Bài toán ra quyết định theo chi phí

ROC-AUC đo khả năng xếp hạng rủi ro trên nhiều ngưỡng.
Chỉ số này không cho biết nên chặn giao dịch nào khi số tiền, chi phí kiểm tra và thiệt hại do chặn nhầm khác nhau.
Hai giao dịch có cùng xác suất gian lận vẫn có thể dẫn tới hai quyết định khác nhau.

### Ma trận tổn thất

[Chính sách v1.1](contracts/decision-policy.json) dùng USD làm đơn vị.
Gọi `A` là số tiền giao dịch, `p` là xác suất gian lận sau calibration và `λ` là phụ phí hàng đợi cho một lượt kiểm tra.
Bảng dưới đây biểu diễn [hàm chi phí dùng chung](shared/decision_policy.py) cho ba hành động.

| Hành động | Giao dịch hợp lệ | Giao dịch gian lận | Tổn thất kỳ vọng |
| --- | ---: | ---: | --- |
| `APPROVE` | 0 | `A` | `p × A` |
| `REVIEW` | `5 + λ` | `4 + λ + 0,2 × A` | `4 + λ + (1 − p) + 0,2 × p × A` |
| `BLOCK` | 25 | 0 | `25 × (1 − p)` |

Mỗi lượt kiểm tra tốn 4 USD. Khách hàng hợp lệ chịu thêm chi phí quy đổi 1 USD.
Chính sách giả định kiểm tra thủ công vẫn bỏ sót 20% gian lận.
Chặn nhầm một giao dịch hợp lệ có chi phí quy đổi 25 USD.
Đây là các giả định của chính sách. Việc đối chiếu chúng với chi phí thực tế cần dữ liệu vận hành.

### Thứ tự ra quyết định

1. Với xác suất đã hiệu chỉnh, tính tổn thất kỳ vọng cho từng hành động và chọn giá trị nhỏ nhất.
2. Khi bằng nhau, ưu tiên `BLOCK`, sau đó `REVIEW` và cuối cùng `APPROVE`.
3. [Bộ quy tắc](backend/app/services/rule_engine.py) xét các quy tắc đang bật theo `priority` rồi `rule_id` tăng dần. Quy tắc khớp đầu tiên có quyền ghi đè quyết định của mô hình.
4. Chỉ quyết định chặn do mô hình đưa ra mới có thể chuyển sang kiểm tra thủ công theo cơ chế exploration. [Trường hợp `RULE_BLOCK`](tests/test_v3_exploration_and_monitoring.py) luôn giữ quyết định chặn.

## 3. Dữ liệu, kiểm định theo thời gian và phòng ngừa rò rỉ

### Phân chia dữ liệu

[Báo cáo dữ liệu](docs/04-ml-reports/eda-temporal-audit.md) ghi nhận 590.540 giao dịch IEEE-CIS trước khi loại vùng giáp ranh, trong đó 20.663 giao dịch gian lận.
IEEE-CIS là tập đánh giá chính. ULB được dùng riêng để kiểm tra độ bền của phương pháp.

| Tập IEEE-CIS | Số giao dịch sau khi phân chia | Vai trò |
| --- | ---: | --- |
| Huấn luyện | 403.214 | Ước lượng tham số mô hình |
| Validation | 80.760 | Lựa chọn cấu hình và hiệu chỉnh xác suất |
| Holdout | 88.581 | Đánh giá lựa chọn đã khóa theo thứ tự thời gian |

Ba tập giữ lại **403.214 + 80.760 + 88.581 = 572.555** giao dịch.
Chênh lệch **590.540 − 572.555 = 17.985** dòng là số giao dịch bị loại ở hai ranh giới thời gian.
[Quy trình phân chia](docs/04-ml-reports/imbalance-ablation-study.md) giữ các giao dịch cùng thời điểm trong cùng tập và loại phần cuối của tập huấn luyện và Validation để tạo khoảng cách 72 giờ trước mỗi tập kế tiếp.
Khi lựa chọn ứng viên `v2.2.0`, mỗi fold mở rộng chỉ dùng dữ liệu quá khứ để huấn luyện và calibration trước khi đánh giá ở giai đoạn kế tiếp.

Quy trình khóa lựa chọn trên Validation bằng SHA-256 trước lượt chấm holdout của phiên bản.
Các phân tích sau đó dùng dự đoán đã lưu. Nhiều phiên bản từng xem cùng holdout, nên việc lựa chọn thí nghiệm về sau vẫn có thể chịu ảnh hưởng của kết quả cũ.
Cần một nhóm giao dịch mới có nhãn trưởng thành để xác nhận khả năng khái quát.

### Hợp đồng 16 đặc trưng tại thời điểm giao dịch

[Hợp đồng v2.0](contracts/feature-contract.json) cố định thứ tự 16 cột và `schema_hash`.

- **Giao dịch hiện tại** gồm `TransactionAmt`, `ProductCD`, `card1`, `addr1` và `P_emaildomain`.
- **Tần suất và chi tiêu theo thẻ** gồm `card_tx_count_1h`, `card_tx_count_24h`, `card_amount_sum_1h` và `card_amount_sum_24h`.
- **Lịch sử thiết bị và email** gồm `device_tx_count_1h`, `device_tx_count_24h` và `distinct_cards_per_email_24h`.
- **Liên kết giữa các thực thể** gồm `device_distinct_cards_24h`, `distinct_cards_per_device_1h`, `distinct_devices_per_card_7d` và `distinct_email_keys_per_card_7d`.

- Với giao dịch tại thời điểm UTC `t`, cửa sổ `[t-W, t)` lấy cả sự kiện tại `t-W` và loại toàn bộ sự kiện trùng `t`.
- Lịch sử rỗng hoặc thiếu khóa thực thể cho giá trị 0. Tổng tiền được cộng theo cent trước khi đổi sang USD.
- `card_uid` của IEEE-CIS kết hợp `card1` và `addr1`. Khóa email nhóm theo tên miền và vùng địa chỉ, nên nhiều người có thể dùng chung khóa.
- [Kiểm thử rò rỉ thời gian](tests/test_temporal_leakage.py) thay đổi giao dịch tương lai và thêm giao dịch cùng thời điểm để xác nhận đặc trưng của giao dịch đích không đổi.

[DuckDB](ml/src/offline_feature_store.py) dựng lịch sử ngoại tuyến. [Redis Lua](backend/app/feature_store/sliding_window.lua) cập nhật cửa sổ trực tuyến.
[FeatureProjectionAdapter](backend/app/ml/serving.py) từ chối thứ tự cột hoặc hash không được nhận diện.
Champion nhận 12 cột theo tên từ cùng vector 16 cột mà Shadow sử dụng.

### Đối soát Chronon

[Chronon](ml/src/chronon_consistency.py) đọc `scoring_outbox.chronon_snapshot`, kiểm tra danh tính giao dịch và dựng lại lịch sử từ đầu bằng DuckDB.
Lấy mẫu ngẫu nhiên các hàng outbox có thể làm mất lịch sử cần cho cửa sổ thời gian.

| Phép kiểm tra | Kết quả | Tầng bằng chứng |
| --- | --- | --- |
| Đối soát 4 giao dịch × 16 cột trên môi trường tạm | `max_abs_diff = 0.0` | `L1_RUNTIME` |
| Cố ý tăng `card_tx_count_1h` thêm 0,001 | `CHRONON_SKEW_DETECTED` | `L2_TEST_PROOF` |

[Báo cáo drift](docs/04-ml-reports/drift-report.md) phân biệt hai phép kiểm tra trên.
Sai số bằng 0 ở mẫu nhỏ chưa xác nhận tính nhất quán liên tục khi sự kiện đến trễ hoặc Redis đạt giới hạn lưu lịch sử.

## 4. Mô hình, calibration và quyết định giữ Champion

### So sánh trên cùng tập holdout

[Hồ sơ mô hình](docs/04-ml-reports/model-card.md) so sánh 88.581 cặp dự đoán trên IEEE-CIS theo chính sách v1.1 với `λ = 0`.
Giữ `λ = 0` giúp tách ảnh hưởng của mô hình khỏi tải vận hành, trong khi bộ điều khiển hàng đợi điều chỉnh `λ` khi phục vụ trực tuyến.
Trên cùng tập nhãn IEEE-CIS, tổn thất mô phỏng của Logistic là 279.862,016 USD và của Always-Approve là 469.609,220 USD.

| Chỉ số | v1.2.0 | v2.0.0 | v2.1.0 | v2.2.0 |
| --- | ---: | ---: | ---: | ---: |
| PR-AUC | 0,201642 | 0,207288 | 0,195022 | 0,196999 |
| CP@100 | 76% | 79% | 74% | 77% |
| ECE | 0,004580 | 0,005095 | 0,003522 | 0,004948 |
| Brier Score | 0,030527 | 0,030647 | 0,030667 | 0,031032 |
| Calibration ratio E/O (nhóm từ 500 USD) | 0,795506 | 0,805398 | 1,119126 | 0,970533 |
| Tổn thất mô phỏng (USD) | 242.039,768 | 243.470,814 | 245.574,894 | 249.987,964 |
| Chênh lệch so với v1.2.0 (USD) | 0,000 | +1.431,046 | +3.535,126 | +7.948,196 |
| Trạng thái | Champion | `HOLD_MODEL_PROMOTION` | `HOLD_MODEL_PROMOTION` | `HOLD_MODEL_PROMOTION` |

CP@100 đo độ chính xác trong 100 thẻ có điểm rủi ro cao nhất. E/O là tỷ số giữa tổng xác suất gian lận dự báo và số ca gian lận quan sát được trong nhóm.

Champion v1.2.0 (DualONNX-1D) kết hợp 60% LightGBM hiệu chỉnh bằng isotonic regression và 40% XGBoost hiệu chỉnh bằng sigmoid.
Shadow v2.2.0 (TriONNX Smooth) kết hợp LightGBM, XGBoost và TabResNet theo tỷ trọng 40/40/20.
Bước calibration của Shadow dùng hồi quy logistic với xác suất tổng hợp và số tiền giao dịch.

### Vì sao không thay mô hình đang phục vụ?

v2.0.0 vượt Champion về PR-AUC (0,207288 so với 0,201642), CP@100 (79% so với 76%) và có E/O gần 1 hơn ở nhóm từ 500 USD (0,805398 so với 0,795506), nhưng tổn thất tăng 1.431,046 USD.
ECE cũng cao hơn (0,005095 so với 0,004580). Theo mục 2, sai lệch xác suất gần ngưỡng quyết định có thể đổi hành động, nhưng ECE toàn tập chưa xác định được nguyên nhân tại ngưỡng.
Ở nhóm từ 500 USD, tổng xác suất gian lận do Shadow dự báo gần số ca quan sát hơn.
Tuy nhiên, dự báo đúng tổng số ca vẫn có thể phân bổ sai rủi ro giữa các giao dịch.
Chi phí duyệt nhầm và chặn nhầm tăng nhiều hơn phần tiết kiệm từ kiểm tra thủ công.

Cả ba ứng viên liên tiếp đều đạt 7/7 kiểm tra thành phần. So với Champion, tổn thất mô phỏng vẫn tăng lần lượt **1.431,046 USD**, **3.535,126 USD** và **7.948,196 USD**.
[Quy tắc thay Champion](backend/app/ml/serving.py) còn yêu cầu tổn thất thấp hơn mô hình đang phục vụ.
Quyết định `HOLD_MODEL_PROMOTION` cho thấy điều kiện kinh tế đã ngăn việc thay mô hình chỉ vì một chỉ số theo nhóm cải thiện.

[Kiểm định mSPRT](ml/src/shadow_msprt.py) dùng `raw_decision` trước exploration để so sánh các cặp có nhãn.
Kết luận hồi cứu `KEEP_CHAMPION` được báo cáo riêng.
Trong kiểm thử với 2.000 cặp cùng chọn `BLOCK`, 60 lần chuyển sang `REVIEW` do exploration vẫn cho mức tiết kiệm trung bình bằng 0.

**Kiểm tra độ bền trên ULB.** Trong [thử nghiệm phụ](docs/04-ml-reports/model-card.md), v2.0 giảm tổn thất mô phỏng từ 4.806,584 xuống 2.558,930 USD và tăng PR-AUC từ 0,034286 lên 0,769196 so với mốc nghiên cứu rc1 được ghi là v1.2.
[Holdout ULB](docs/04-ml-reports/imbalance-ablation-study.md) kéo dài chưa đầy một tuần, chỉ có 52 ca dương tính trên 42.724 giao dịch. Kết quả này không thay đổi điều kiện triển khai trên IEEE-CIS.

Nhánh nghiên cứu `feat/v3-apex-training` có trạng thái `HOLD_V3_RESEARCH`. Kết quả của nhánh này nằm ngoài phạm vi bản phát hành `v3.0.0` trên `main`.

## 5. Kiến trúc phục vụ giao dịch của v3.0.0

[ADR-008](docs/02-architecture/adr/ADR-008-v3-single-tx-slim-worker-and-secure-defaults.md) mô tả cơ chế ghi giao dịch, giới hạn tải và worker.
[ADR-009](docs/02-architecture/adr/ADR-009-v3-bounded-exploration-7proxy-drift-and-chronon-parity.md) bổ sung cách lưu quyết định, đối soát và triển khai tương thích ngược.

```mermaid
flowchart TB
    subgraph sync["Sync Hot Path"]
        C["Client POST /v1/scoring"] --> F["FastAPI + Gradient2"]
        F --> X["HTTP 503 + Retry-After"]
        F --> H["Redis Lua + PostgreSQL history"] --> M["ONNX Champion + policy, rules và exploration"]
        M --> T["PostgreSQL TX1: CTE + advisory lock"] --> P["Redis projection"] --> Y["HTTP 200"]
    end
    subgraph bg["Async Plane"]
        A["AsyncProjectionBatcher + sweeper"]
        S["Shadow runner"] --> V["shadow_predictions"]
        O["Outbox relay"] --> K["Redpanda / Kafka"] --> W["Slim worker"] --> E["Kho sự kiện"]
        N["Chronon"] --> Q["DuckDB replay"]
    end
    P --> A
    T --> S
    T --> O
    T --> N
```

<details>
<summary>Ví dụ payload POST /v1/scoring (khớp OpenAPI v1.1.0)</summary>

Yêu cầu `application/json` với header `Idempotency-Key: sample`
```json
{
  "external_tx_id": "demo", "amount": 120, "tx_timestamp": "2026-12-01T11:00:00Z",
  "card_uid": "card_2001_addr_110",
  "features": {"TransactionAmt": 120, "ProductCD": "W", "card1": 2001, "addr1": 110, "P_emaildomain": "gmail.com"}
}
```

Phản hồi HTTP 200 minh họa từ fixture, không dùng để suy ra điểm thực của yêu cầu trên.
```json
{
  "transaction_id": "demo", "calibrated_prob": 0.2, "decision": "REVIEW", "latency_ms": 1.0,
  "model_version": "v1.2.0-DualONNX-c0743ae9a25e7975",
  "schema_hash": "0c1e2c5e9cd8a7caaf26f028f2bf419019f3debbd9c3c4f86b87273d243ea140"
}
```

</details>

[FastAPI](backend/app/api/routes.py) nhận yêu cầu theo [OpenAPI v1.1.0](contracts/openapi.yaml). [Gradient2](backend/app/core/admission_control.py) điều chỉnh giới hạn theo độ trễ từng worker. Khi hết slot hoặc DB connection pool đạt 85%, API trả `503`. Client chờ theo `Retry-After: 1` rồi thử lại với cùng `Idempotency-Key`.
Redis Lua đọc sliding windows và cấu hình cùng lượt. [Lua CAS](backend/app/services/config_cache.py) ngăn ghi đè bằng `config_epoch` cũ. PostgreSQL đối chiếu phiên bản đã commit ngay cả khi Redis chưa nhận thông báo.
[Luồng chấm điểm](backend/app/services/scoring_service.py) chạy ONNX Runtime trước bước ghi, lấy giải thích cho quyết định khác `APPROVE` và giao việc cho Shadow sau commit.

### Bảo toàn ACID và xử lý yêu cầu trùng

Trên hot path, một CTE trong TX1 (single-TX) ghi giao dịch, dự đoán, hồ sơ nếu cần và outbox. `pg_advisory_xact_lock` khóa theo thẻ đến hết giao dịch.
Khi khởi động, [backend](backend/app/main.py) kiểm tra `synchronous_commit` và từ chối chạy bản phát hành nếu giá trị là `off`.

| Tình huống | Hành vi đã kiểm thử |
| --- | --- |
| 20 yêu cầu đồng thời, cùng khóa và nội dung | Cùng kết quả HTTP 200, một giao dịch, một dự đoán, một hồ sơ, một outbox và một lần tăng bộ đếm Redis |
| Dùng lại khóa với nội dung khác | HTTP 409, giữ nguyên giao dịch đã ghi |
| 20 yêu cầu cùng kết thúc một hồ sơ với cùng `expected_version` | Optimistic locking cho phép một cập nhật, 19 yêu cầu nhận HTTP 409 |
| Lỗi giữa các bước ghi | PostgreSQL rollback toàn bộ giao dịch |

Xem [hợp đồng sự kiện và khóa](contracts/events-and-locks.md) cùng [kiểm thử ACID và tranh chấp](tests/test_scoring_acid_and_locks.py).

### Cập nhật lịch sử và phát sự kiện

- Sau commit, Redis cập nhật lịch sử theo mã giao dịch. [AsyncProjectionBatcher](backend/app/services/projection_batcher.py) ghi nhận `projected` theo lô, nên cờ này có thể trễ hơn lần ghi Redis.
- Mỗi yêu cầu xử lý tối đa 5 bản ghi pending outbox trên hot path. Sweeper xử lý các hàng đã tồn tại hơn 5 giây mà vẫn có `projected=false`, kể cả khi thẻ không phát sinh giao dịch mới.
- [Outbox relay](backend/app/workers/outbox_relay.py) cập nhật `published` sau xác nhận của broker. Việc phát sự kiện và cập nhật lịch sử có hai trạng thái xác nhận độc lập.
- Trên `transactions.scored`, khóa Kafka là `card_uid`. [Consumer](backend/app/workers/stream_consumer.py) loại sự kiện trùng bằng `event_id`, có giá trị bằng `transaction_id`.

[Migration 0009](backend/alembic/versions/0009_outbox_isolated_columns.py) áp dụng Expand-and-Contract, tách `traceparent` và `chronon_snapshot` thành hai cột. Trigger chuyển metadata khi backfill và khi các phiên bản cùng ghi. Bộ lọc v2.2.1 vẫn loại được `_policy` và `_shadow` khi rollback.
Relay loại khóa bắt đầu bằng `_` ở mọi cấp JSON và chuyển `traceparent` qua header Kafka. `L1_RUNTIME` xác nhận dấu vết W3C khớp từ HTTP qua TX1, Kafka tới nhật ký consumer.
[Image worker](infra/Dockerfile.worker) tách khỏi môi trường suy luận. Backend và worker chạy dưới tài khoản non-root có UID `10001`, dùng read-only root filesystem và không dùng bind-mount.

## 6. Giám sát vòng kín và đánh giá chính sách phản thực

### Thu thập nhãn có kiểm soát

Chặn tất định có thể khiến kết quả giao dịch không bao giờ được quan sát (selective labels). [Bounded exploration](backend/app/services/exploration.py) đưa một phần nhóm này vào kiểm tra thủ công.

```mermaid
flowchart LR
    B["ML BLOCK <= 150 USD"] --> R["HMAC-SHA256 3% -> REVIEW"] --> T["TX1: raw_decision + propensity"]
    T --> L["Nhãn sớm và chargeback"]
    L --> O["OPE: DR + CUPED + GST"] --> G["Quản trị Champion/Shadow"]
    L --> D["7 proxy drift"] --> G
```

- Chỉ xét quyết định `BLOCK` từ mô hình với số tiền tối đa 150 USD. Mọi quyết định từ quy tắc được giữ nguyên.
- HMAC-SHA256 kết hợp `external_tx_id` với salt dùng chung giữa các worker để gán nhóm ổn định. Bản phát hành mặc định chuyển khoảng 3% số giao dịch đủ điều kiện sang `REVIEW`.
- TX1 lưu `raw_decision`, `decision`, `is_explored` và `logged_propensity`. Trong nhóm đủ điều kiện, xác suất của hành động đã phục vụ là 0,03 cho `REVIEW` và 0,97 cho `BLOCK`.
- Để tắt exploration, đặt `FRAUD_EXPLORATION_RATE=0.0` và tạo lại backend đồng bộ, giữ nguyên salt. Kiểm thử xác nhận giao dịch được chọn vẫn là `BLOCK` với propensity bằng 1.

### Phạm vi suy luận từ nhãn quan sát được

[Đánh giá chính sách phản thực](ml/src/counterfactual_ope.py) dùng Doubly Robust để kết hợp dự báo tổn thất out-of-fold với phần sai số đã hiệu chỉnh theo propensity.
Nếu nhóm quan sát chỉ có `BLOCK` và `REVIEW`, hệ thống từ chối ước lượng chính sách đích chọn `APPROVE` vì thiếu overlap.
Xác suất được đưa đi kiểm tra và xác suất đã nhận được nhãn trưởng thành là hai đại lượng khác nhau.

CUPED dùng thông tin trước can thiệp để giảm phương sai. Kiểm định tuần tự theo nhóm (GST) dùng Lan-DeMets với biên O'Brien-Fleming.
Cần chọn trước kiểm định chính và lịch phân tích để kiểm soát ngân sách sai số khi xem kết quả nhiều lần.

### Phát hiện thay đổi quan hệ giữa đặc trưng và nhãn

[Bộ giám sát tổng hợp](ml/src/composite_drift.py) theo dõi bảy nhóm tín hiệu gồm phân phối đặc trưng, điểm và tỷ trọng hành động, khoảng Venn-ABERS và sai số calibration theo nhóm số tiền, bất đồng giữa mô hình, nhãn sớm theo nguồn hồ sơ, độ tươi của nhãn và dữ liệu exploration, cùng thay đổi từ nguồn dữ liệu và vùng thiếu quan sát.
Để loại ảnh hưởng của exploration, hệ thống so `raw_decision` với `shadow_decision`.

[Thí nghiệm concept drift](docs/04-ml-reports/drift-report.md) giữ nguyên 400 vector, điểm và hành động, rồi đổi 200 nhãn của nhóm exploration từ 0 sang 1.
Phân phối đặc trưng ổn định nhưng quan hệ $P(Y \mid X)$ thay đổi.
Kiểm định Fisher phát hiện thay đổi ở nhóm exploration trong khi kiểm tra đặc trưng không phát cảnh báo.
Đây là bằng chứng `L2_TEST_PROOF` trên dữ liệu tổng hợp có tín hiệu mạnh. Khả năng phát hiện thay đổi nhỏ trong vận hành vẫn cần đo riêng.

## 7. Kiểm chứng hiệu năng và mức độ sẵn sàng của hệ thống ML

### Hiệu năng và ngoại lệ khi phát hành

[Báo cáo độ trễ](docs/03-performance/latency-benchmark-report.md) ghi lại các phép đo Disk-WAL tại hai mức đồng thời `c=25` và `c=50`.
Trong mỗi cặp số dưới đây, giá trị bên trái ứng với 25 client, bên phải ứng với 50 client.

| Phiên bản dịch vụ | Phép đo | Worker / giới hạn kết nối DB | RPS ở c=25 / c=50 | p95 ở c=25 / c=50 (ms) |
| --- | --- | ---: | ---: | ---: |
| v1.2.0 | Một lượt | 1 / 40 | 93,985 / 84,377 | 332,255 / 850,783 |
| v2.0.0 | Một lượt | 3 / 72 | 69,474 / 63,011 | 413,561 / 991,038 |
| v2.1.0 | Một lượt | 3 / 72 | 264,136 / 226,466 | 129,184 / 298,785 |
| v2.2.0 / v2.2.1 | Một lượt ở v2.2.0 | 3 / 72 | 267,336 / 257,496 | 116,582 / 260,751 |
| v3.0.0 · PR-16 | Trung vị 3 lượt | 3 / 72 | 284,828 / 281,782 | 106,305 / 229,104 |
| v3.0.0 · PR-18 | Trung vị 3 lượt, chỉ HTTP 200 | 3 / 72 | 259,550 / 291,022 | 112,438 / 213,925 |

Ở `c=50`, v1.2.0 dùng hết 40/40 kết nối DB nên không đạt tiêu chí về dung lượng dù không có lỗi HTTP.
Từ v2.0.0, cấu hình đo chuyển sang ba worker với tổng giới hạn 72 kết nối.
Dịch vụ v2.1.0 vẫn dùng bộ mô hình đánh giá v2.0.0. Bản v2.2.1 kế thừa số đo v2.2.0.
Khác biệt về cấu hình, mô hình thực thi và số lượt đo giới hạn khả năng quy mức tăng RPS cho một thay đổi riêng lẻ.

### Đối chiếu hai mốc của v3.0.0

PR-16 và PR-18 đều chạy với `fsync=on` và `synchronous_commit=on`. Mỗi lượt tại mỗi mức tải gồm 20 yêu cầu warmup và 150 yêu cầu đo.
Throughput tính mọi phản hồi. Goodput chỉ tính HTTP 200 trên cùng khoảng thời gian.
Bảng dưới đây dùng trung vị ba lượt cho RPS và p95. Cột HTTP 503 cộng số lần từ chối trong cả ba lượt PR-18.

| c | Goodput PR-16 (RPS) | Tổng RPS PR-18 | Goodput PR-18 (RPS) | Thay đổi goodput | p95 HTTP 200 (ms) | HTTP 503 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 284,828 | 259,550 | 259,550 | −8,87% | 112,438 | 0/450 |
| 50 | 281,782 | 329,847 | 291,022 | +3,28% | 213,925 | 56/450 |

**Ở `c=50`**, khi cả ba worker giảm về mức sàn, tổng số slot đồng thời là `3 x 16 = 48`.
Mỗi worker áp dụng giới hạn riêng nên việc phân bố kết nối cũng ảnh hưởng đến load shedding.
Cả ba lượt đều trả mã thoát 1 do có HTTP 503. Tổng RPS cao hơn 313 nhưng goodput trung vị vẫn dưới mục tiêu 313 RPS.

**Ở `c=25`**, cả 450 yêu cầu đều thành công. Goodput từng lượt dao động từ 252,887 đến 284,571 RPS.
Trung vị giảm 8,87%. PR-16 chạy thêm các mức tải thấp trước khi đo, làm thay đổi lịch sử kết nối và admission control.
Ba lượt đo ngắn chưa đủ để tách ảnh hưởng của từng thay đổi hay kết luận mức giảm chỉ do biến thiên ngẫu nhiên.

[Waiver của v3.0.0](CHANGELOG.md) ghi nhận cả hai giới hạn.
Lượt đo riêng với `--profile` xác nhận `write_scopes=1` và `tx2_ms=0.000` trên các yêu cầu thành công.
Độ trễ ASGI tuần tự và p95 dưới tải đồng thời phản ánh hai điều kiện đo khác nhau. Trong hai phép đo riêng, p95 của 100 yêu cầu liên tiếp trên cùng thẻ sau warmup là 19,116 ms, còn p95 đến khi nhận header HTTP 503 lúc quá tải là 0,848 ms.

### Mức độ sẵn sàng theo Google ML Test Score

[Bảng đánh giá 28 tiêu chí](docs/04-ml-reports/ml-test-score-v3.md) áp dụng cách chấm nội bộ theo Breck và cộng sự.
Một kiểm tra tự động đầy đủ được 1 điểm, bằng chứng một phần được 0,5 điểm, thiếu bằng chứng được 0 điểm.
Điểm chung bằng điểm thấp nhất trong bốn nhóm.

| Nhóm tiêu chí | v2.2.1 | v3.0.0 (PR-18) |
| --- | ---: | ---: |
| Dữ liệu | 3,5 | 4,0 |
| Mô hình | 2,5 | 3,0 |
| Hạ tầng | 5,5 | 5,5 |
| Giám sát | 4,5 | 5,5 |
| **Automated Readiness** | **2,5/7,0** | **3,0/7,0** |

Giám sát tăng từ 4,5 lên 5,5 nhờ hai tiêu chí cùng tăng 0,5 điểm.
Chronon phát hiện sai lệch được chủ động đưa vào dữ liệu. Kiểm thử nhãn sớm xác nhận cảnh báo concept drift và sai số calibration theo nhóm số tiền.
Nhóm mô hình giới hạn điểm chung ở 3,0 vì còn thiếu đối chiếu với tổn thất thực, kiểm chứng đầy đủ việc tinh chỉnh siêu tham số và đánh giá tác động theo nhóm khách hàng.

### Khoảng trống quan sát thực tế (Production Observation Gap)

- Chargeback sau 30–60 ngày và tương quan giữa các tín hiệu thay thế với tổn thất thực — `NOT_VERIFIED`
- Ít nhất 312 mẫu exploration độc lập có kết quả kiểm toán — `NOT_VERIFIED`
- Hiệu quả tài chính, chi phí `REVIEW` và tải hàng đợi dài hạn — `NOT_VERIFIED`
- Độ bao phủ và phân bố tác động giữa các nhóm khách hàng — `NOT_VERIFIED`
- Cảnh báo từ nguồn dữ liệu đến người trực, tuổi mô hình, SLO và sai lệch đặc trưng liên tục — `NOT_VERIFIED`

## 8. Cấu trúc kho mã và hướng dẫn tái lập

```text
.
|-- contracts/   # Đặc trưng, chính sách, API, sự kiện và máy trạng thái
|-- shared/      # Đặc tả đặc trưng và phép tính tổn thất dùng chung
|-- ml/          # Cấu hình, dữ liệu ngoại tuyến, huấn luyện và giám sát
|-- backend/     # FastAPI, ONNX Runtime, worker và migration Alembic
|-- infra/       # Dockerfile và cấu hình Compose
|-- scripts/     # Kiểm tra hợp đồng, đo hiệu năng và đánh giá bằng chứng
|-- tests/       # Kiểm thử đơn vị, tích hợp, tranh chấp và phục hồi
+-- docs/        # Quyết định kiến trúc, báo cáo ML và hiệu năng
```

### A. Xác minh nhanh sau khi `git clone`

Các bước này không cần dữ liệu riêng hay trọng số. Riêng `verify_compose.py` cần Docker Compose để kiểm tra cấu hình, không khởi động dịch vụ.
Chạy PowerShell tại thư mục gốc. [Cấu hình dự án](pyproject.toml) yêu cầu Python từ 3.11 và tách các nhóm phụ thuộc theo nhiệm vụ.
Môi trường đã kiểm chứng dùng Python 3.14.3. Nếu đã có Python >= 3.11, có thể bỏ `--python 3.14.3` để `uv` chọn trình thông dịch tương thích. Để so sánh điểm lịch sử, kho mã cục bộ cần có tag `v2.2.1`.

```powershell
uv sync --locked --all-groups --python 3.14.3
uv lock --check
uv run --locked --all-groups python scripts/ast_guards.py
uv run --locked --all-groups python scripts/verify_contracts.py
uv run --locked --all-groups python scripts/verify_compose.py
uv run --locked --all-groups python scripts/ml_test_score_audit.py --json
```

### B. Tái lập đầy đủ kiểm thử tích hợp, Docker và benchmark

Cần Docker và Compose hỗ trợ `!reset`, `!override`. [Git loại trừ](.gitignore) dữ liệu và trọng số.
Trước khi chạy toàn bộ kiểm thử, khôi phục các bộ dữ liệu và kết quả đã khóa trong `ml/data/processed/` từ nguồn tin cậy.
Đặt hai bộ tệp phục vụ trong `ml/artifacts/v12/runtime/` và `ml/artifacts/v22/runtime/`, rồi đối chiếu 11 SHA-256 với [danh mục phát hành](backend/app/ml/release.json).

```powershell
$bundles = (Get-Content -Raw -Encoding utf8 backend/app/ml/release.json | ConvertFrom-Json).bundles
foreach ($v in $bundles.PSObject.Properties) {
    foreach ($f in $v.Value.PSObject.Properties) {
        $path = "ml/artifacts/$($v.Name)/runtime/$($f.Name)"
        if ((Get-FileHash -LiteralPath $path -Algorithm SHA256 -ErrorAction Stop).Hash -ne $f.Value) { throw $path }
    }
}
```
[Script xác minh](scripts/verify_platform.py) dùng hai image `:local` với `--no-build --pull never`.
Nếu đã có đúng hai image của phiên bản cần kiểm tra, có thể bỏ qua hai lệnh `docker build` bên dưới.
```powershell
uv run --locked --all-groups pytest -W error -v tests/test_v3_systems_platform.py tests/test_v3_exploration_and_monitoring.py
uv run --locked --all-groups pytest -v tests/ --tb=short
docker build -f infra/Dockerfile.backend -t fintech-fraud-shield/backend:local .
docker build -f infra/Dockerfile.worker -t fintech-fraud-shield/worker:local .
uv run --locked --all-groups python scripts/verify_platform.py
```

[Script xác minh](scripts/verify_platform.py) tạo môi trường tạm với thông tin xác thực riêng, kiểm tra migration `0009 → 0007 → 0009`, chạy thử các dịch vụ và dọn tài nguyên.
Để tái lập phép đo, chạy từng lệnh riêng. Lặp lại lệnh Disk-WAL ba lần và lưu cả kết quả có mã thoát 1.

```powershell
uv run --locked --all-groups python scripts/benchmark_latency.py --mode asgi
uv run --locked --all-groups python scripts/benchmark_latency.py --mode container-disk-load --concurrency 25,50
```

## 9. Giới hạn, threat model và hướng phát triển

- **Quyền quản trị.** [Cấu hình phát hành](infra/docker-compose.release.yml) bắt buộc xác thực. Bảo vệ `X-Admin-Token` và tách riêng `FRAUD_EXPLORATION_SALT`. Token hợp lệ vẫn nhận HTTP 409 nếu ứng viên chưa đủ điều kiện thay Champion.
- **Dữ liệu nhạy cảm.** Snapshot chứa khóa tổng hợp `card_uid` (`card1 + addr1`, không phải số thẻ thanh toán PAN) và số tiền. Hạn chế quyền đọc và thời gian lưu outbox. Theo dõi giao dịch đến trễ và giới hạn 500 sự kiện gần nhất trên mỗi thực thể của Redis.
- **Dung lượng image.** Backend sau lần build cuối có 382.411.208 byte. So với mốc lịch sử 400.000.000 byte của [v2.2.0](docs/03-performance/latency-benchmark-report.md), phần chênh lệch là 17.588.792 byte. Cần đo lại mỗi khi đổi phụ thuộc.
- **Migration trên bảng lớn.** Lập kế hoạch backfill, đo thời gian giữ khóa và kiểm tra rollback trước rolling deploy. Downgrade 0009 làm mất metadata trong hai cột mới.
- **Chi phí quét outbox.** [Truy vấn `PENDING_AGE`](backend/app/services/projection_batcher.py) tìm `min(created_at)` trên các hàng chưa có `projected=true`. [Chỉ mục hiện có](backend/app/db/models.py) dùng `transaction_id`. Nên đo kế hoạch truy vấn trước khi bổ sung partial index trên `created_at` với điều kiện `WHERE NOT projected`.
- **Nhãn trễ và năng lực phục vụ.** Ưu tiên theo dõi một nhóm giao dịch mới qua 30–60 ngày để đối chiếu tổn thất và chi phí kiểm tra. Đo lại goodput cùng tỷ lệ HTTP 503 dưới tải kéo dài trước khi thay đổi giới hạn tiếp nhận.
