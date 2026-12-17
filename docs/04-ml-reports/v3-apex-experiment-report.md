# WAVE_13 · Gate B · v3.0-APEX

**HOLD_V3_RESEARCH.** Giữ Champion v1.2.0. Trên 88.581 giao dịch IEEE-CIS, V3 giảm loss 1.720,694 USD và tăng CP@100 từ 76% lên 82%. Khoảng tin cậy 95% theo ngày của khoản tiết kiệm chứa 0. Mô hình chỉ thắng W1 và W4. PR-AUC giảm, còn mSPRT trả về `KEEP_CHAMPION`.

## Quyết định và giới hạn bằng chứng

| Điều kiện đồng thời | Kết quả | Đạt |
| --- | --- | --- |
| Loss < 242,039.768 USD và mSPRT cho phép đổi Champion | 240,319.074 USD · KEEP_CHAMPION | Không |
| Thắng ít nhất 3/4 cửa sổ | 2/4 | Không |
| PR-AUC ≥ 0.201642 | 0.194769 | Không |
| Parity < 1e-5, ONNX ≤ 8 MB, CPU p95 ≤ 2.5 ms, kiểm tra leakage sạch | 1.4454e-7 · 1.885230 MB · 0.231710 ms · diff 0.0 | Có |

**Adaptive Holdout Reuse Disclosure.** Nhiều thế hệ đã dùng cùng khoảng Holdout. Các kết quả trước có thể đã ảnh hưởng tới thiết kế V3. Khoảng tin cậy và mSPRT mang tính chẩn đoán, chưa hiệu chỉnh cho việc thử nhiều thế hệ. Cần một giai đoạn dữ liệu mới để xác nhận độc lập. Không có thay đổi serving hay quyết định triển khai tự động.

## 1. Dữ liệu và đặc trưng nhân quả

Sắp xếp theo TransactionDT, TransactionID. Các giao dịch cùng timestamp đọc cùng trạng thái lịch sử trước khi cập nhật. Gate A cung cấp 501.959 dòng trước START = 13.151.880. Sau embargo 72 giờ, 494.138 dòng đủ điều kiện cho refit. Toàn bộ lựa chọn dùng prefix. Trong lượt quét 590.540 dòng sau khóa, 28 cột chung và 6 cột mở rộng trên prefix đều khớp tuyệt đối (max_abs_diff = 0.0).

Đột biến ở t+1s, t−29d, t−1s và t−62d không thay đổi feature tại t. Đổi nhãn Cal và Check không đổi TE, tần suất, biên PLE hay RankGauss. Các kiểm tra này giới hạn ở những đường dữ liệu đã kiểm thử.

### G1-Apex

15F gồm G0 và ba cột stateless của G1. 17F thêm cờ FX và phần cent nguyên. 18F dùng đủ G1 của Gate A. 21F thêm ba cột FX và 24F thêm ba chuẩn hóa theo card1 và ProductCD. Các biến FX dùng số tiền thô trước làm tròn. Mỗi lần nâng cấp phải tiết kiệm ít nhất 500 USD theo Risk-Adj và thắng ít nhất 4/5 fold so với tập gọn đang giữ. Risk-Adj = trung bình + 0.5 × độ lệch chuẩn tổng thể. Loss và Δ theo USD, dấu âm của Δ loss là tốt.

| Tập | F1 | F2 | F3 | F4 | F5 | Risk-Adj | So với | Δ | Thắng | Kết luận |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 15F | 118,921.718 | 116,218.920 | 129,975.062 | 107,533.062 | 107,229.170 | 120,173.802 | — | 0.000 | 0 | BASE |
| 17F | 120,453.242 | 115,771.960 | 132,035.932 | 108,204.828 | 104,312.154 | 121,025.345 | 15F | 851.543 | 2 | DROP |
| 18F | 116,819.164 | 115,233.656 | 128,929.412 | 106,944.984 | 106,850.134 | 119,009.395 | 15F | -1,164.407 | 5 | KEEP |
| 21F | 119,724.728 | 116,151.282 | 129,368.824 | 107,343.688 | 106,320.838 | 120,030.413 | 18F | 1,021.018 | 1 | DROP |
| 24F | 122,354.074 | 115,128.354 | 130,127.964 | 109,036.042 | 106,031.864 | 120,935.428 | 18F | 1,926.033 | 2 | DROP |

| Cột mới · tổng gain | 15F | 17F | 18F | 21F | 24F |
| --- | --- | --- | --- | --- | --- |
| amt_ratio_product_30d | — | — | — | — | 113,966.27 |
| amt_decimal_cents | 122,612.16 | 117,497.60 | 118,431.87 | 112,673.80 | 109,818.72 |
| amt_ratio_card1_30d | — | — | — | — | 34,556.90 |
| amt_ratio_last_tx | — | — | 27,027.74 | 26,212.38 | 24,565.42 |
| amt_zscore_card1_30d | — | — | — | — | 23,652.44 |
| amt_zscore_card_30d | — | — | 29,834.90 | 30,178.98 | 22,554.68 |
| amt_ratio_card_30d | — | — | 30,207.61 | 30,071.02 | 21,034.48 |
| amt_cents_int | — | 5,612.45 | — | 5,171.69 | 5,282.04 |
| is_foreign_fx_amt | — | 4,140.25 | — | 4,009.26 | 3,720.32 |
| is_round_amt | 456.12 | 456.93 | 313.80 | 333.48 | 798.94 |
| amt_frac_precision | — | — | — | 754.97 | 571.30 |
| amt_log1p | 4.68 | 9.08 | 10.49 | 0.00 | 0.00 |

**Redis Lua cho F_star 18F.** Giữ G0 theo hợp đồng. Khóa card_uid = (card1, addr1). Tính log1p, phần lẻ và cờ tròn tiền trong O(1) từ số cent của hợp đồng. ZSET theo thời gian chứa event ID duy nhất. HASH lưu số cent, n, mean, M2 và giao dịch gần nhất. Trước khi đọc, loại ts < t−30d bằng Welford nghịch, giữ đúng biên trái. Đọc cả nhóm ts = t trước khi thêm nhóm đó. Dùng độ lệch chuẩn tổng thể, sàn một cent, trả 0 khi thiếu lịch sử. Giữ số tiền gần nhất kể cả sau 30 ngày. Chống trùng theo event ID. Mỗi lần thêm hoặc xóa ZSET tốn O(log N), thao tác HASH O(1). Cần hoàn tất dọn cửa sổ trước snapshot. Đây là đặc tả nghiên cứu, chưa triển khai Redis.

## 2. Huấn luyện và chọn ensemble

Mỗi fold mở rộng Train với hai embargo 72 giờ trước Cal và Check. Train chia 12 block thời gian, giữ chung timestamp. Mỗi block chỉ dùng bảng từ block trước đó và lịch sử xa hơn. Prior ban đầu 0.03. card1 co về prior ProductCD, addr1 và P_emaildomain co về trung bình huấn luyện với m = 20. Tần suất tương đối là log((count + 1)/(N + K)). Tra cứu Cal và Check đóng băng tại cuối Train. XGB dùng 5 cột one-hot ProductCD. TabM dùng chỉ số 0 cho UNK và embedding 6 × 4.

| Fold | Train | Cal | Check | Check bắt đầu | Check kết thúc |
| --- | --- | --- | --- | --- | --- |
| 1 | 247878 | 30440 | 39531 | 7327500 | 8275264 |
| 2 | 287391 | 27029 | 39531 | 8275288 | 9389463 |
| 3 | 323511 | 31053 | 39531 | 9389501 | 10467978 |
| 4 | 367066 | 29178 | 39531 | 10468027 | 11633583 |
| 5 | 404722 | 31338 | 39532 | 11633653 | 12892631 |

### Focused sweep F3–F5

60 lần fit, tối ưu Risk-Adj của binary logloss trên Check, early stopping trên Cal. Learning rate 0.075, tối đa 240 vòng, patience 24. Mỗi cấu hình dùng trọng số đều.

| Nhánh | ID | Cấu hình | F3 | F4 | F5 | Risk-Adj | Chọn |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tuned | 1 | num_leaves=24, min_child_samples=40, colsample_bytree=0.5, reg_lambda=1.0 | 0.144110 | 0.120767 | 0.121147 | 0.134132 |  |
| Tuned | 2 | num_leaves=24, min_child_samples=200, colsample_bytree=0.5, reg_lambda=10.0 | 0.144147 | 0.121134 | 0.121158 | 0.134234 |  |
| Tuned | 3 | num_leaves=24, min_child_samples=100, colsample_bytree=0.7, reg_lambda=1.0 | 0.144827 | 0.121494 | 0.120594 | 0.134581 |  |
| Tuned | 4 | num_leaves=24, min_child_samples=40, colsample_bytree=0.7, reg_lambda=10.0 | 0.144989 | 0.120997 | 0.120390 | 0.134520 |  |
| Tuned | 5 | num_leaves=32, min_child_samples=100, colsample_bytree=0.5, reg_lambda=1.0 | 0.144672 | 0.121082 | 0.120455 | 0.134372 |  |
| Tuned | 6 | num_leaves=32, min_child_samples=40, colsample_bytree=0.5, reg_lambda=10.0 | 0.143897 | 0.120314 | 0.119686 | 0.133599 |  |
| Tuned | 7 | num_leaves=32, min_child_samples=200, colsample_bytree=0.7, reg_lambda=1.0 | 0.144753 | 0.120878 | 0.120392 | 0.134360 |  |
| Tuned | 8 | num_leaves=32, min_child_samples=100, colsample_bytree=0.7, reg_lambda=10.0 | 0.144080 | 0.120675 | 0.120194 | 0.133891 |  |
| Tuned | 9 | num_leaves=48, min_child_samples=200, colsample_bytree=0.5, reg_lambda=1.0 | 0.144239 | 0.120772 | 0.119440 | 0.133845 |  |
| Tuned | 10 | num_leaves=48, min_child_samples=100, colsample_bytree=0.5, reg_lambda=10.0 | 0.144560 | 0.120626 | 0.120066 | 0.134126 |  |
| Tuned | 11 | num_leaves=48, min_child_samples=40, colsample_bytree=0.7, reg_lambda=1.0 | 0.143126 | 0.120636 | 0.119127 | 0.133117 | ✓ |
| Tuned | 12 | num_leaves=48, min_child_samples=200, colsample_bytree=0.7, reg_lambda=10.0 | 0.144357 | 0.120266 | 0.119417 | 0.133795 |  |
| DepthWise | 1 | grow_policy=depthwise, max_depth=6, max_leaves=0, colsample_bytree=0.5, reg_lambda=1.0 | 0.143355 | 0.120189 | 0.119441 | 0.133212 |  |
| DepthWise | 2 | grow_policy=depthwise, max_depth=6, max_leaves=0, colsample_bytree=0.5, reg_lambda=10.0 | 0.142681 | 0.120643 | 0.120235 | 0.133096 | ✓ |
| DepthWise | 3 | grow_policy=depthwise, max_depth=6, max_leaves=0, colsample_bytree=0.7, reg_lambda=1.0 | 0.144558 | 0.120467 | 0.120199 | 0.134118 |  |
| DepthWise | 4 | grow_policy=depthwise, max_depth=6, max_leaves=0, colsample_bytree=0.7, reg_lambda=10.0 | 0.143309 | 0.120890 | 0.120385 | 0.133539 |  |
| LossGuide | 1 | grow_policy=lossguide, max_depth=6, max_leaves=32, colsample_bytree=0.5, reg_lambda=1.0 | 0.143033 | 0.121185 | 0.120842 | 0.133544 |  |
| LossGuide | 2 | grow_policy=lossguide, max_depth=6, max_leaves=32, colsample_bytree=0.5, reg_lambda=10.0 | 0.143425 | 0.120886 | 0.119831 | 0.133488 | ✓ |
| LossGuide | 3 | grow_policy=lossguide, max_depth=6, max_leaves=32, colsample_bytree=0.7, reg_lambda=1.0 | 0.143877 | 0.120715 | 0.119440 | 0.133626 |  |
| LossGuide | 4 | grow_policy=lossguide, max_depth=6, max_leaves=32, colsample_bytree=0.7, reg_lambda=10.0 | 0.143705 | 0.121128 | 0.120724 | 0.133889 |  |

### So sánh 10 ứng viên

Tuned, PRAUC (PR-AUC Stop), HighReg, TimeDecay và SoftAmt là LightGBM. PRAUC chỉ đổi metric dừng sang average_precision. TimeDecay dùng exp(−0.008 × age_days). Đối chứng SoftAmt theo brief Vanderschueren dùng 1 + 0.20 × log1p(min(amount, 2000)). DepthWise và LossGuide dùng XGBoost CUDA. Oblivious là CatBoost cài sẵn.

TabM-mini dùng một seed 42, 32 đầu song song, hidden 128, 3 block residual, AdamW, BCE trung bình, cosine 10 epoch và SWA ba checkpoint tốt nhất cùng quỹ đạo. Cả hai dùng median Train và cờ thiếu. PLE dùng cây một chiều tối đa 16 bin với bề rộng tối thiểu 1e-6. PBLD dùng RankGauss nội suy cắt ngọn và các thành phần sin/cos. Mỗi ONNX thần kinh gồm cả tiền xử lý. PLE chiếm 431.857 byte và PBLD 285.780 byte.

| Ứng viên | F1 | F2 | F3 | F4 | F5 | Risk-Adj | PR-AUC TB | Max parity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tuned | 122,458.306 | 110,174.664 | 119,032.218 | 105,571.204 | 106,639.626 | 116,160.602 | 0.252011 | 2.59e-07 |
| PRAUC | 122,404.438 | 112,345.292 | 121,020.156 | 105,822.286 | 107,052.194 | 117,174.412 | 0.248162 | 2.58e-07 |
| HighReg | 120,767.054 | 111,126.996 | 120,630.550 | 108,401.140 | 107,161.282 | 116,578.779 | 0.233758 | 1.89e-07 |
| TimeDecay | 118,352.128 | 113,602.042 | 120,026.506 | 108,463.252 | 110,026.256 | 116,350.363 | 0.246551 | 2.19e-07 |
| SoftAmt | 122,032.294 | 112,549.694 | 120,392.828 | 105,959.148 | 107,926.764 | 117,003.007 | 0.246613 | 2.89e-07 |
| DepthWise | 123,735.224 | 111,744.576 | 120,262.376 | 106,249.446 | 110,161.990 | 117,693.794 | 0.244006 | 0 |
| LossGuide | 123,184.092 | 111,811.092 | 118,195.248 | 107,165.590 | 108,398.714 | 116,788.318 | 0.245922 | 0 |
| Oblivious | 119,400.008 | 112,935.890 | 122,129.434 | 108,577.734 | 112,086.754 | 117,517.736 | 0.235932 | 2.26e-07 |
| PLE | 125,160.160 | 115,297.950 | 123,746.702 | 106,331.186 | 109,142.362 | 119,709.962 | 0.226708 | 1.8e-07 |
| PBLD | 121,080.038 | 113,738.258 | 121,037.552 | 108,778.570 | 111,921.472 | 117,788.175 | 0.222394 | 5.6e-08 |

Các mức loss trên dùng temperature alignment riêng trên Cal. Xếp hạng này dùng cùng Check cho chọn mô hình và đo ứng viên, vì vậy có thể lạc quan.

### Aligned-Logit và Aligned-Prob

Caruana chạy 20 bước với trọng số bội 0.05. Khi thêm thành viên mới, yêu cầu giảm Risk-Adj ít nhất 300 USD và thắng tối thiểu 3 fold. Giới hạn 4 ONNX, 8.0 MB. Greedy dùng tổng p95 từng thành viên làm ước lượng chi phí. Đo lại toàn bộ bundle sau refit. Aligned-Prob tốt hơn trước calibration, còn Aligned-Logit đạt loss thấp nhất sau calibration.

| Blend | Trọng số | Risk-Adj trước calibration |
| --- | --- | --- |
| logit | 30.00% Tuned + 35.00% TimeDecay + 35.00% Oblivious | 115,209.695 |
| prob | 40.00% Tuned + 60.00% PBLD | 115,041.443 |

| Blend | Calibrator | Risk-Adj | FP_block gộp | Trạng thái |
| --- | --- | --- | --- | --- |
| logit | Platt | 115,681.005 | 0.6297% | Đạt trần FP |
| logit | Beta | 115,259.347 | 0.6329% | Đạt trần FP |
| logit | Isotonic | 115,377.692 | 0.6707% | Đạt trần FP |
| logit | Platt+TailHinge | 115,253.156 | 0.7217% | Đạt trần FP |
| logit | Beta+TailHinge | 115,150.323 | 0.7238% | Chọn |
| prob | Platt | 116,087.991 | 0.6618% | Đạt trần FP |
| prob | Beta | 115,982.077 | 0.6644% | Đạt trần FP |
| prob | Isotonic | 116,199.514 | 0.6686% | Đạt trần FP |
| prob | Platt+TailHinge | 115,968.619 | 0.7564% | Loại |
| prob | Beta+TailHinge | 116,089.744 | 0.7569% | Loại |

### 4-Slice Calibration Audit

FP_block tính trên giao dịch hợp lệ của năm Check gộp, trần 0.75%. Hinge chỉ áp dụng trên 500 USD sau Platt hoặc Beta, từ 50 nhãn dương trong lát, phạt L2 alpha = 10, hệ số cuối chạm trần 0.35. Bias = tổng xác suất dự đoán / tổng nhãn dương. A/R/B là APPROVE, REVIEW, BLOCK.

| Tập | USD | N | Fraud | Tổng xác suất | Bias | Loss |
| --- | --- | --- | --- | --- | --- | --- |
| Check gộp | < 50 | 62653 | 2644 | 2,674.538 | 1.011550 | 65,654.384 |
| Check gộp | [50, 100) | 53678 | 1636 | 1,561.876 | 0.954692 | 87,025.170 |
| Check gộp | [100, 500) | 72865 | 2578 | 2,655.796 | 1.030177 | 305,209.568 |
| Check gộp | ≥ 500 | 8460 | 548 | 409.947 | 0.748078 | 105,679.588 |
| Holdout | < 50 | 28330 | 1208 | 1,101.757 | 0.912051 | 27,249.214 |
| Holdout | [50, 100) | 23943 | 660 | 800.779 | 1.213301 | 35,117.760 |
| Holdout | [100, 500) | 32558 | 997 | 1,725.001 | 1.730191 | 135,410.698 |
| Holdout | ≥ 500 | 3750 | 218 | 247.321 | 1.134499 | 42,541.402 |

## 3. Refit và khóa trước Holdout

| F5 | Train | Cal | Vòng Tuned / TimeDecay / CatBoost | Loss USD |
| --- | --- | --- | --- | --- |
| A | 393349 | 44642 | 108 / 129 / 224 | 107,654.690 |
| B | 446413 | 70869 | 148 / 115 / 181 | 103,216.638 |

A dùng 10% cuối làm validation mới. B dùng trung vị lấy phần nguyên của best_iter F3–F4, hiệu chỉnh bằng OOF của chính hai fold này, loại đoạn embargo trước F5. B giảm 4.438,052 USD. Refit cuối cập nhật sang F4–F5 với 79.063 mẫu OOF và 195 / 157 / 208 vòng. F5 cũng tham gia chọn cấu hình nên phép so refit mang tính nội bộ.

V3ApexInferenceBundle chạy NumPy và ONNX Runtime, từ vector 18F đã tính đến quyết định của policy v1.1. p95 gồm lookup, suy luận, blend, calibration và quyết định trên một dòng. Phép đo không bao gồm Redis hay HTTP. Smoke gồm 200 mẫu có NaN và cột hằng, 4 kiến trúc, 0.54 s, sai số xác suất tối đa 3.39e-8. Xác minh cuối trên 2.000 mẫu.

SHA-256 của validation lock và receipt ghi độc quyền trước khi quét toàn bộ dữ liệu là `5d715d24340406ac3fb035b889845d131649b52b449f5cbf2c374ca7ab3811a5`. Mã băm cache dự đoán là `886faf012051bc8d79f51cd52d5ad7c2864a89da6f662850e5582182632579b8`.

| ONNX | SHA-256 |
| --- | --- |
| Oblivious.onnx | 60387e66249414f13f56102aa66a2e752a3e9332c97a8a4cc38e7d1e8532353b |
| TimeDecay.onnx | 5981793e91626726e29d2a9d5c2ba5cb393f826b3290ca5ff91dc65b55b7f171 |
| Tuned.onnx | 3847fd941be497a1e8757e4e9fb0fa56f05a728854023e63c3a3d80150c4673e |

## 4. IEEE-CIS · 5 thế hệ

Mỗi thế hệ dùng cùng thứ tự nhãn, số tiền, thời gian và card_uid. V1.2–V2.2 lấy từ replay đã đối chiếu SHA-256. V3 chạy một lần sau receipt. CP@100 lấy 100 thẻ có điểm cực đại cao nhất. Chi phí thực hiện theo nhãn và hành động v1.1. Khoảng PR-AUC và chênh lệch dùng cùng 1.000 mẫu bootstrap theo dòng, có xử lý điểm bằng nhau.

| Phiên bản | PR-AUC | 95% CI | 95% CI Δ PR-AUC | CP@100 | Loss USD | Δ loss | Bias ≥ 500 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1.2.0 | 0.201642 | [0.188655, 0.216031] | [0.000000, 0.000000] | 76.00% | 242,039.768 | 0.000 | 0.795506 |
| v2.0.0 | 0.207288 | [0.192396, 0.222052] | [0.000741, 0.009939] | 79.00% | 243,470.814 | 1,431.046 | 0.805398 |
| v2.1.0 | 0.195022 | [0.181847, 0.209161] | [-0.012432, -0.000669] | 74.00% | 245,574.894 | 3,535.126 | 1.119126 |
| v2.2.0 | 0.196999 | [0.183163, 0.210505] | [-0.010971, 0.001114] | 77.00% | 249,987.964 | 7,948.196 | 0.970533 |
| v3.0-APEX | 0.194769 | [0.182500, 0.207252] | [-0.019016, 0.003802] | 82.00% | 240,319.074 | -1,720.694 | 1.134499 |

| Phiên bản | A / R / B | ECE | Brier | Δ < 50 | Δ [50, 100) | Δ [100, 500) | Δ ≥ 500 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1.2.0 | 80.49% / 18.80% / 0.71% | 0.004580 | 0.030527 | 0.000 | 0.000 | 0.000 | 0.000 |
| v2.0.0 | 80.67% / 18.54% / 0.79% | 0.005095 | 0.030647 | -188.336 | 453.584 | 195.786 | 970.012 |
| v2.1.0 | 81.84% / 17.29% / 0.88% | 0.003522 | 0.030667 | 195.326 | 304.802 | 2,266.198 | 768.800 |
| v2.2.0 | 80.36% / 18.54% / 1.09% | 0.004948 | 0.031032 | -921.740 | 831.876 | 6,182.260 | 1,855.800 |
| v3.0-APEX | 81.12% / 16.93% / 1.95% | 0.009313 | 0.031899 | -1,706.180 | -1,950.960 | 10,674.698 | -8,738.252 |

### Daily Block Bootstrap và mSPRT

Tiết kiệm = loss v1.2 − loss ứng viên. Gộp chênh lệch từng cặp theo ngày TransactionDT // 86400 rồi lấy lại 31 block có hoàn lại, 2.000 lần, seed 42. Khoảng percentile 95% giữ phụ thuộc nội ngày nhưng không mô hình hóa tương quan qua ngày. mSPRT dùng cấu hình mặc định của repository. Mean và LCB theo USD/giao dịch.

| Phiên bản | Tiết kiệm USD | 95% CI theo ngày | Mean | p_n | LCB | mSPRT |
| --- | --- | --- | --- | --- | --- | --- |
| v2.0.0 | -1,431.046 | [-5,963.011, 2,893.248] | -0.016155 | 1.000000 | -0.262478 | KEEP_CHAMPION |
| v2.1.0 | -3,535.126 | [-8,568.652, 1,345.775] | -0.039908 | 1.000000 | -0.308507 | KEEP_CHAMPION |
| v2.2.0 | -7,948.196 | [-17,386.377, -4.752] | -0.089728 | 1.000000 | -0.372419 | KEEP_CHAMPION |
| v3.0-APEX | 1,720.694 | [-28,615.103, 21,741.053] | 0.019425 | 1.000000 | -0.470470 | KEEP_CHAMPION |

### Ngân sách runtime

V1.2–V2.2 dùng số liệu đo lịch sử và tổng số byte ONNX trong runtime hiện có. Các phép đo cũ có thể khác phạm vi và môi trường. Chỉ V3 được đo lại toàn bộ trong lượt này. MB tính theo hệ thập phân.

| Phiên bản | ONNX MB | Max abs diff | CPU p95 ms |
| --- | --- | --- | --- |
| v1.2.0 | 0.916636 | 3.76e-07 | 0.097615 |
| v2.0.0 | 0.897172 | 2.88914e-07 | 0.390895 |
| v2.1.0 | 0.903474 | 1.80636e-06 | 0.044900 |
| v2.2.0 | 1.051962 | 7.14711e-07 | 0.739255 |
| v3.0-APEX | 1.885230 | 1.44541e-07 | 0.231710 |

## 5. Ổn định theo thời gian và TreeSHAP

Bốn cửa sổ có cùng độ dài thời gian. Kích thước mẫu khác nhau. W2 thua 4,042 USD nên vẫn tính là một lần thua.

| Cửa sổ | N | Loss v1.2 | Loss V3 | Δ USD | Bias v1.2 | Bias V3 | PR-AUC v1.2 | PR-AUC V3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W1 | 23725 | 60,466.734 | 54,753.370 | -5,713.364 | 1.133759 | 1.492351 | 0.180571 | 0.267518 |
| W2 | 22358 | 55,162.924 | 55,166.966 | 4.042 | 0.889836 | 1.171886 | 0.200879 | 0.160178 |
| W3 | 22604 | 60,056.846 | 73,028.690 | 12,971.844 | 0.815292 | 1.198219 | 0.234162 | 0.150641 |
| W4 | 19894 | 66,353.264 | 57,370.048 | -8,983.216 | 0.571226 | 0.903054 | 0.197965 | 0.314039 |

| Δ loss USD | < 50 | [50, 100) | [100, 500) | ≥ 500 |
| --- | --- | --- | --- | --- |
| W1 | -743.488 | -854.786 | -2,840.690 | -1,274.400 |
| W2 | 22.854 | 417.482 | 1,613.346 | -2,049.640 |
| W3 | -374.866 | 85.546 | 13,720.764 | -459.600 |
| W4 | -610.680 | -1,599.202 | -1,818.722 | -4,954.612 |

Trong W3, riêng lát [100, 500) tăng 13.720,764 USD. Trên toàn Holdout, bias lát này đạt 1,730191, tương đương dự báo 1.725 ca trên 997 ca thực. Lát ≥ 500 USD tiết kiệm 8.738,252 USD. Tỷ lệ BLOCK tăng từ 0,71% lên 1,95%. Trong 85.498 giao dịch hợp lệ, FP_block đạt 1,6258%, vượt trần chọn calibrator 0,75% dù trên Check gộp chỉ là 0,7238%. Đây là rủi ro vận hành cần xem xét ngay cả khi loss tổng thấp hơn.

Dùng exact TreeSHAP trên raw margin của nhánh TimeDecay (35%), 5.000 mẫu không hoàn lại mỗi cửa sổ. Cosine và Spearman so sánh vector trung bình trị tuyệt đối của 24 cột đầu vào sau encoding. Top 8 dùng trung bình có trọng số theo số giao dịch từng cửa sổ. Kết quả chỉ giải thích nhánh TimeDecay.

| Cửa sổ | Cosine so W1 | ρ so W1 | Cosine so trước | ρ so trước |
| --- | --- | --- | --- | --- |
| W1 | 1.000000 | 1.000000 | — | — |
| W2 | 0.997923 | 0.951304 | 0.997923 | 0.951304 |
| W3 | 0.997592 | 0.967826 | 0.999438 | 0.982609 |
| W4 | 0.999699 | 0.980870 | 0.997900 | 0.973913 |

| Top 8 | Cột | W1 | W2 | W3 | W4 | Weighted mean abs SHAP |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | card1_te | 0.556424 | 0.573449 | 0.598636 | 0.540199 | 0.567849 |
| 2 | amt_decimal_cents | 0.412398 | 0.382571 | 0.386414 | 0.395079 | 0.394349 |
| 3 | TransactionAmt | 0.216345 | 0.212120 | 0.207829 | 0.219244 | 0.213756 |
| 4 | P_emaildomain | 0.102771 | 0.112793 | 0.114107 | 0.104129 | 0.108498 |
| 5 | is_round_amt | 0.105813 | 0.096600 | 0.098584 | 0.101824 | 0.100747 |
| 6 | ProductCD | 0.096257 | 0.107559 | 0.101253 | 0.096306 | 0.100396 |
| 7 | card_amount_sum_24h | 0.099034 | 0.096418 | 0.102822 | 0.099738 | 0.099499 |
| 8 | addr1_te | 0.079324 | 0.092404 | 0.088368 | 0.081014 | 0.085313 |

### Top 8 Weighted Rank

Xếp hạng theo mean abs SHAP giảm dần trong từng cửa sổ, rồi lấy trung bình thứ hạng có trọng số theo số giao dịch. Thứ hạng nhỏ hơn cho biết mức ảnh hưởng lớn hơn. Hai cách tổng hợp đổi vị trí ProductCD và card_amount_sum_24h.

| Cột | W1 | W2 | W3 | W4 | Hạng trung bình |
| --- | --- | --- | --- | --- | --- |
| card1_te | 1 | 1 | 1 | 1 | 1.0000 |
| amt_decimal_cents | 2 | 2 | 2 | 2 | 2.0000 |
| TransactionAmt | 3 | 3 | 3 | 3 | 3.0000 |
| P_emaildomain | 5 | 4 | 4 | 4 | 4.2678 |
| is_round_amt | 4 | 6 | 7 | 5 | 5.4949 |
| card_amount_sum_24h | 6 | 7 | 5 | 6 | 5.9972 |
| ProductCD | 7 | 5 | 6 | 7 | 6.2400 |
| addr1_te | 8 | 8 | 9 | 8 | 8.2552 |

## 6. ULB · Transfer

Đối chứng công thức mô hình trên 48 giờ dữ liệu PCA ẩn danh với 42.724 dòng Holdout, 52 nhãn dương và embargo một giờ. Giữ siêu tham số cây từ IEEE-CIS. Huấn luyện lại Tuned, DepthWise, LossGuide và TabM-mini-PLE k=32. Dùng ô ProductCD hằng, không có liên kết thực thể hay TE thẻ. Greedy sau temperature alignment chọn 100% DepthWise, Beta, 166 vòng refit theo F4–F5. P@100 tính theo giao dịch. Kết quả không xác thực khả năng chuyển giao feature thực thể.

| ULB | PR-AUC | P@100 | Loss USD | Δ loss | ECE | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| v1.2 blend | 0.747297 | 40.00% | 3,334.110 | 0.000 | 0.000813 | 0.000684 |
| V3 transfer | 0.755804 | 39.00% | 2,713.730 | -620.380 | 0.000313 | 0.000424 |

## 7. Kiểm chứng và phạm vi

| Kiểm tra | Kết quả |
| --- | --- |
| pytest -W error -v tests/test_v3_apex.py | 22 passed, 0 failed, 0 skipped, 0 warnings |
| pytest -v tests/ --tb=short | 194 passed, 0 failed, 0 skipped, 0 warnings |
| ast_guards, verify_contracts, verify_compose | Exit 0 |
| ruff check ., mypy backend/app ml/src, uv lock --check | Exit 0, 61 file nguồn, 175 package |
| git diff --check, SHA-256 | Exit 0, 13/13 file đóng băng, 11/11 artifact runtime giữ nguyên |
| Docker của các project test | 0 container, 0 volume, 0 network còn lại |

Smoke đầu tiên dừng vì ngưỡng LightGBM vượt miền float32. Sau khi xử lý các ngưỡng đặc biệt, smoke với -W error đã đạt. Trong train F1, PyTorch cảnh báo về mảng nhãn Arrow chỉ đọc. Đường nạp CUDA đã được sửa để sao chép nhãn. Không đổi giá trị nhãn và không huấn luyện lại các fold đã chạy. Lần ghi cây giải thích đầu tiên lỗi ghi nối trước khóa. Refit lặp lại bằng cách ghi UTF-8 một lần tái lập đúng loss A/B.

Trong thư viện IEEE-CIS, peak working set ghi nhận là 1.967.493.120 byte. Mức GPU lớn nhất ghi nhận ở các lần kiểm tra là 1.259.864.064 byte. Chỉ số GPU kết hợp peak bộ nhớ dự trữ của PyTorch với lấy mẫu bộ nhớ thiết bị giữa các lượt, có thể bỏ sót đỉnh tức thời của thư viện khác.

**Kết luận.** Giữ v1.2.0 trên production. Với nghiên cứu tiếp theo, ưu tiên kiểm tra calibration lát [100, 500) trên giai đoạn mới và đánh giá riêng chi phí BLOCK. Giữ nguyên khóa và cache của lần chấm này.
