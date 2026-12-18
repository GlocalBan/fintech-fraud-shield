# Fintech Fraud Shield

[1. Tổng quan](#1-current-serving-state-and-evidence) · [2. Chi phí](#2-bài-toán-ra-quyết-định-theo-chi-phí) · [3. Dữ liệu](#3-dữ-liệu-kiểm-định-theo-thời-gian-và-phòng-ngừa-rò-rỉ) · [4. Mô hình](#4-mô-hình-calibration-và-quyết-định-giữ-champion) · [5. Kiến trúc](#5-kiến-trúc-phục-vụ-giao-dịch-của-v300) · [6. Giám sát](#6-giám-sát-vòng-kín-và-đánh-giá-chính-sách-phản-thực) · [7. Kiểm chứng](#7-kiểm-chứng-hiệu-năng-và-mức-độ-sẵn-sàng-của-hệ-thống-ml) · [8. Tái lập](#8-cấu-trúc-kho-mã-và-hướng-dẫn-tái-lập) · [9. Giới hạn](#9-giới-hạn-threat-model-và-hướng-phát-triển)
## 1. Current serving state and evidence

Fintech Fraud Shield scores transactions in real time. The ACID scoring path persists each decision in one PostgreSQL transaction. Redis Lua supplies online history, ONNX Runtime evaluates the active model, and separate workers publish and consume outbox events. The immutable serving milestone is `v3.0.0` (`4e8cb3b`). The active Champion is `v1.2.0 DualONNX-1D` and the `v2.2.0` Challenger runs in shadow mode.

| Area | Current state | Evidence |
| --- | --- | --- |
| Serving models | Champion `v1.2.0 DualONNX-1D`, Shadow `v2.2.0`, `HOLD_MODEL_PROMOTION` | `L2_TEST_PROOF` · [Release manifest](backend/app/ml/release.json) |
| Alembic head | `0010_outbox_pending_age` indexes unprojected rows by `created_at` | `L3_STATIC_SOURCE` · [Migration](backend/alembic/versions/0010_outbox_pending_age.py) |
| Packaged runtime | Backend 382,420,063 bytes (<400 MB), worker 119,535,695–119,535,698 bytes (<150 MB), UID `10001`, read-only root filesystems, zero bind mounts | `L1_RUNTIME` · [Packaged release](docs/03-performance/soak-and-chaos-v3.4.md#packaged-release--l1_runtime) |
| Disk-backed soak and recovery | H17 verified at `c=25` for 30 min at 100 RPS and `c=50` for 15 min at 150 RPS. H18–H20 verified live recovery and data integrity. | `L1_RUNTIME` · [Soak and chaos report](docs/03-performance/soak-and-chaos-v3.4.md) |
| Google ML Test Score | 3.0 overall (Model 2 = 0, Model 4 = 0.5, Model 6 = 1.0), 5/5 Production Observation Gaps `NOT_VERIFIED` | `L2_TEST_PROOF` · [Audit evidence](docs/04-ml-reports/ml-test-score-v3.md) |

`L1_RUNTIME` covers observed behavior on the measured stack. `L2_TEST_PROOF` covers tests and reproducible offline studies. `L3_STATIC_SOURCE` describes checked-in implementation. `NOT_VERIFIED` marks claims that still lack evidence for their stated scope.

### Evidence map

| Report | Tier | Scope |
| --- | --- | --- |
| [v3.1 · Closed-loop delayed feedback](docs/04-ml-reports/closed-loop-simulator-v3.1.md) | `L2_TEST_PROOF` | Offline simulation of delayed labels, review capacity and drift |
| [v3.2 · Contextual exploration and retraining](docs/04-ml-reports/contextual-exploration-v3.2.md) | `L2_TEST_PROOF` | Offline evaluation of exploration, delayed-label learning and sequential monitoring |
| [v3.3 · Decision-focused learning and causal graph stress tests](docs/04-ml-reports/dfl-causal-graph-v3.3.md) | `L2_TEST_PROOF` | Offline development study of tail costs, event-time graphs and slice gates |
| [v3.4 · Release verification on disk-backed storage](docs/03-performance/soak-and-chaos-v3.4.md) | `L1_RUNTIME` and `L2_TEST_PROOF` | Packaged runtime, migration compatibility, sustained load and resilience |

The offline studies leave the online serving path and Champion unchanged. Historical release decisions are recorded in the [changelog](CHANGELOG.md).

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

[The platform verifier](scripts/verify_platform.py) creates a disposable stack with scoped credentials, checks migration compatibility through `0010`, exercises the services and cleans up its resources.
Để tái lập phép đo, chạy từng lệnh riêng. Lặp lại lệnh Disk-WAL ba lần và lưu cả kết quả có mã thoát 1.

```powershell
uv run --locked --all-groups python scripts/benchmark_latency.py --mode asgi
uv run --locked --all-groups python scripts/benchmark_latency.py --mode container-disk-load --concurrency 25,50
```

## 9. Giới hạn, threat model và hướng phát triển

- **Quyền quản trị.** [Cấu hình phát hành](infra/docker-compose.release.yml) bắt buộc xác thực. Bảo vệ `X-Admin-Token` và tách riêng `FRAUD_EXPLORATION_SALT`. Token hợp lệ vẫn nhận HTTP 409 nếu ứng viên chưa đủ điều kiện thay Champion.
- **Dữ liệu nhạy cảm.** Snapshot chứa khóa tổng hợp `card_uid` (`card1 + addr1`, không phải số thẻ thanh toán PAN) và số tiền. Hạn chế quyền đọc và thời gian lưu outbox. Theo dõi giao dịch đến trễ và giới hạn 500 sự kiện gần nhất trên mỗi thực thể của Redis.
- **Image budget.** The measured v3.4 backend leaves 17,579,937 bytes below its 400 MB ceiling. The worker stays below 150 MB in both measured builds.
- **Migration trên bảng lớn.** Lập kế hoạch backfill, đo thời gian giữ khóa và kiểm tra rollback trước rolling deploy. Downgrade 0009 làm mất metadata trong hai cột mới.
- **Outbox scan cost.** `PENDING_AGE` uses the partial index on `created_at` with `WHERE NOT projected`. Isolated index DML overhead and per-PID H20-A breaker recovery remain `NOT_VERIFIED`. [v3.4 evidence limits](docs/03-performance/soak-and-chaos-v3.4.md#evidence-limits)
- **Nhãn trễ và năng lực phục vụ.** Ưu tiên theo dõi một nhóm giao dịch mới qua 30–60 ngày để đối chiếu tổn thất và chi phí kiểm tra. Đo lại goodput cùng tỷ lệ HTTP 503 dưới tải kéo dài trước khi thay đổi giới hạn tiếp nhận.
