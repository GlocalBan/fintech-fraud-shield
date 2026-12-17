# ML Test Score · PR-17

## Automated Readiness

Ánh xạ nội bộ theo [Breck et al. (2017)](https://storage.googleapis.com/gweb-research2023-media/pubtools/4156.pdf). Mỗi mục nhận 1 điểm nếu có kiểm tra tự động cho phạm vi ghi trong bảng, 0,5 nếu mới có bằng chứng một phần hoặc cần kiểm tra thủ công và 0 nếu chưa chứng minh được. Ở hàng 0 điểm, đường dẫn chỉ ra kiểm tra gần nhất còn thiếu điều kiện.

Chạy `python scripts/ml_test_score_audit.py` tại gốc repo để dựng bảng hoặc thêm `--json` để lấy cả hai bộ 28 hàng. Script đọc cây hiện tại và nội dung tag bằng `git show`, kiểm tra đường dẫn, tên hàm và dấu hiệu kiểm chứng. Phải chạy riêng pytest và smoke release để xác nhận L2 và L1. Cột tag là kiểm kê mã lịch sử, không phải lần chạy lại test cũ.

| Khu vực | v2.2.1 | PR-17 |
| --- | ---: | ---: |
| Data | 3.5 | 4.0 |
| Model | 3.0 | 3.0 |
| Infrastructure | 5.5 | 5.5 |
| Monitoring | 4.5 | 5.5 |
| Overall = min | 3.0 | 3.0 |

Mốc 4,5 và mục tiêu 6,5 phải kiểm tra riêng cho từng khu vực và điểm thấp nhất. Chỉ gọi mức tổng thể là Exceptional khi điểm thấp nhất vượt 5,0.

| ID | Tiêu chí | v2.2.1 | PR-17 | Phạm vi và giới hạn | Bằng chứng hiện tại |
| --- | --- | ---: | ---: | --- | --- |
| Data 1 | Schema đầu vào | 1.0 | 1.0 | Kiểm tra giá trị, thứ tự và cột lạ. | `tests/test_data_validation.py::test_extra_and_reordered_columns`<br>`tests/test_data_validation.py::test_invalid_features` |
| Data 2 | Lợi ích từng feature | 0.0 | 0.0 | Chỉ có so sánh mô hình, thiếu ablation từng cột. | `docs/04-ml-reports/model-card.md` |
| Data 3 | Chi phí từng feature | 0.5 | 0.5 | Có ngân sách Lua chung, thiếu phân bổ theo cột. | `tests/test_online_offline_parity.py::test_live_redis_parity` |
| Data 4 | Ràng buộc chọn feature | 1.0 | 1.0 | Khóa projection 16 cột và loại cột ngoài danh sách. | `scripts/verify_contracts.py::main`<br>`tests/test_training_and_calibration.py::test_contract_projection` |
| Data 5 | Bảo vệ dữ liệu | 0.0 | 0.5 | Đã chặn metadata riêng trên bus. Thiếu kiểm chứng lưu giữ và xóa dữ liệu. | `backend/app/workers/outbox_relay.py`<br>`tests/test_v3_exploration_and_monitoring.py::test_kafka_strips_private_keys` |
| Data 6 | Thời gian thêm feature | 0.0 | 0.0 | Thêm được nhóm graph, chưa đo thời gian từ đề xuất đến phục vụ. | `tests/test_entity_graph.py::test_schema_v2` |
| Data 7 | Kiểm thử feature | 1.0 | 1.0 | Redis so với DuckDB, sự kiện tương lai và sự kiện đồng thời. | `tests/test_online_offline_parity.py::test_live_redis_parity`<br>`tests/test_temporal_leakage.py::test_mutating_future_and_adding_simultaneous_sibling_cannot_change_target`<br>`tests/test_training_and_calibration.py::test_contract_projection` |
| Model 1 | Quản lý và review đặc tả | 0.5 | 0.5 | Có cấu hình và khóa phiên bản. Chưa kiểm chứng mọi lượt review. | `backend/app/ml/release.json`<br>`ml/configs/train_config.yaml` |
| Model 2 | Proxy so với kết quả kinh doanh | 0.0 | 0.0 | Loss mô phỏng, thiếu đối chiếu tổn thất thật. | `tests/test_policy_evaluation.py::test_slice_boundaries_and_realized_loss` |
| Model 3 | Tuning toàn bộ hyperparameter | 0.0 | 0.0 | Có lựa chọn calibration, thiếu bằng chứng tuning toàn bộ. | `tests/test_policy_evaluation.py::test_selection_is_temporal_and_validation_only` |
| Model 4 | Suy giảm theo tuổi model | 0.5 | 0.5 | Có AP theo tuần, chưa tách tác động của lịch retrain. | `docs/04-ml-reports/imbalance-ablation-study.md` |
| Model 5 | So sánh baseline đơn giản | 1.0 | 1.0 | Gate với Logistic và Always-Approve. | `tests/test_policy_evaluation.py::test_promotion_fails_closed` |
| Model 6 | Chất lượng theo lát | 1.0 | 1.0 | Kiểm tra bias và loss theo lát số tiền. | `tests/test_policy_evaluation.py::test_selection_is_temporal_and_validation_only`<br>`tests/test_policy_evaluation.py::test_slice_boundaries_and_realized_loss` |
| Model 7 | Inclusion | 0.0 | 0.0 | Lát số tiền chưa đo tác động lên nhóm khách hàng. | `tests/test_policy_evaluation.py::test_slice_boundaries_and_realized_loss` |
| Infrastructure 1 | Tái lập huấn luyện | 0.5 | 0.5 | Có seed và quy trình tái lập. Thiếu hai lần huấn luyện đối chứng. | `docs/04-ml-reports/model-card.md`<br>`ml/configs/train_config.yaml` |
| Infrastructure 2 | Unit test đặc tả model | 1.0 | 1.0 | Kiểm tra khóa, fold, encoder và runtime. | `tests/test_onnx_parity.py::test_validation_thresholds`<br>`tests/test_rolling_v22.py::test_locked_runtime` |
| Infrastructure 3 | Tích hợp toàn pipeline | 0.5 | 0.5 | Kiểm tra bundle đến serving. Chưa chạy liền mạch từ train tới deploy. | `tests/test_final_v22.py::test_release_same_snapshot` |
| Infrastructure 4 | Gate trước khi phục vụ | 1.0 | 1.0 | Từ chối ứng viên không đạt và kiểm tra manifest. | `backend/app/ml/serving.py`<br>`tests/test_policy_evaluation.py::test_promotion_fails_closed` |
| Infrastructure 5 | Chẩn đoán dự đoán | 1.0 | 1.0 | Kiểm tra đóng góp top 3 và tính hữu hạn. | `tests/test_onnx_parity.py::test_selective_shap` |
| Infrastructure 6 | Canary trước rollout | 0.5 | 0.5 | Có shadow trên cùng vector và kiểm tra cô lập. Chưa có canary chia lưu lượng thật. | `tests/test_final_v22.py::test_release_same_snapshot`<br>`tests/test_scoring_acid_and_locks.py::test_shadow_isolation` |
| Infrastructure 7 | Rollback | 1.0 | 1.0 | Kiểm tra lại phiên bản và phục vụ sau restart. | `tests/test_rollout.py::test_rollback_restart` |
| Monitoring 1 | Thông báo thay đổi upstream | 0.5 | 0.5 | CI bắt sai hash. Chưa xác minh thông báo từ chủ nguồn dữ liệu. | `.github/workflows/ci.yml`<br>`scripts/verify_contracts.py::main` |
| Monitoring 2 | Bất biến train và serve | 1.0 | 1.0 | Kiểm tra ngoại lệ input và payload phục vụ. | `tests/test_data_validation.py::test_invalid_features`<br>`tests/test_scoring_acid_and_locks.py::test_scoring_conformance` |
| Monitoring 3 | Đồng nhất train và serve | 0.5 | 1.0 | Đọc snapshot đã lưu, replay và bắt skew tiêm vào. | `ml/src/chronon_consistency.py::compare_snapshots`<br>`scripts/verify_platform.py::verify_replay`<br>`tests/test_v3_exploration_and_monitoring.py::test_chronon_point_in_time` |
| Monitoring 4 | Tuổi model | 0.0 | 0.0 | Thời điểm nhãn và tuổi model là hai đồng hồ khác nhau. Thiếu cảnh báo tuổi model. | `backend/app/ml/release.json` |
| Monitoring 5 | Ổn định số | 1.0 | 1.0 | Kiểm tra xác suất hữu hạn và parity native/ONNX. | `tests/test_onnx_parity.py::test_tensor_parity` |
| Monitoring 6 | Hồi quy hiệu năng | 1.0 | 1.0 | Đo p95 và kiểm tra lỗi, degraded, pool ở tải đĩa. | `scripts/benchmark_latency.py`<br>`tests/test_benchmark_latency.py::test_benchmark_gate`<br>`tests/test_benchmark_latency.py::test_disk_fail_closed` |
| Monitoring 7 | Chất lượng dự đoán phục vụ | 0.5 | 1.0 | Kiểm tra cảnh báo concept drift bằng nhãn sớm và residual trên fixture. | `ml/src/composite_drift.py::evaluate_composite_7proxy_drift`<br>`tests/test_final_v22.py::test_realized_windows`<br>`tests/test_v3_exploration_and_monitoring.py::test_composite_conditional_drift_and_freshness` |

## Production Observation Gap

- Chargeback sau 30–60 ngày và tương quan giữa proxy với tổn thất thật — `NOT_VERIFIED`
- Ít nhất 312 mẫu exploration độc lập có kết quả kiểm toán — `NOT_VERIFIED`
- Hiệu quả tài chính, chi phí REVIEW và tải hàng đợi dài hạn — `NOT_VERIFIED`
- Độ bao phủ nhóm khách hàng và tác động phân phối — `NOT_VERIFIED`
- Cảnh báo upstream tới người trực, tuổi model, SLO và skew liên tục — `NOT_VERIFIED`
