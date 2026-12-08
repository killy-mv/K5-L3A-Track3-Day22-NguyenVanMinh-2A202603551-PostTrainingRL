# Báo cáo Day 22 — RLVR với GRPO và DAPO

## 1. Môi trường và nguồn run

- Fork public: https://github.com/killy-mv/K5-L3A-Track3-Day22-NguyenVanMinh-2A202603551-PostTrainingRL
- Run train và kết quả Dev được tạo từ code CP0–CP3; commit khóa protocol trước Held-out là `480a13d` (`CP4: lock protocol`). Kết quả Held-out được chấm và lưu ở commit `71b2cf6` (`CP4: evaluate heldout`).
- GPU: NVIDIA Tesla T4, kiến trúc `sm_75`, FP16. Môi trường Colab ghi trong `results/own/manifest.json`: Python 3.13.16, PyTorch 2.14.1+cu130, TRL 1.19.0, Transformers 5.24.1, PEFT 0.22.0, Accelerate 1.16.0.
- Môi trường core trên laptop: Python 3.12.10, pytest 8.4.2. Các adapter là LoRA; mỗi file `adapter_model.safetensors` có 43.672.224 byte, dưới giới hạn 50 MB.
- Model nền: `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`. Seed train 22; sinh đánh giá dùng seed 2222.

Nguồn: `results/preflight.json`, `results/own/manifest.json`, `results/protocol.json`, lịch sử commit Git.

## 2. Dữ liệu và calibration

- Có 240 ID train cho mỗi profile. GRPO lấy 240 ID từ pool train; phân bố: `pack_damage` 65, `restock` 60, `shortfall` 59, `three_batches` 56.
- DAPO dùng đúng 240 ID đã lọc, cân bằng 60 ID mỗi họ bài.
- Dev có 160 prompt, 40 prompt mỗi họ trong bốn họ train/dev. Held-out có 200 prompt hoàn toàn thuộc hai họ giữ lại: `two_channels` 100 và `two_sites` 100.
- Với G = 8, calibration dự đoán tỷ lệ nhóm zero-std là 0,422746 cho `train_grpo` và 0,027722 cho `train_dapo`. Đây là dự đoán trước train từ bảng pass-rate, không phải tỷ lệ cố định trong suốt quá trình tối ưu.

Nguồn: `results/data/manifest.json`, `results/calibration.json`, `results/own/manifest.json`.

## 3. Trace và training metrics

Mỗi profile train 60 optimizer steps, `num_generations=8`, `num_iterations=2`. Do rollout reuse, log đánh dấu khoảng một nửa số step là `rollout_reused=true`: rollout mới được sinh một lần rồi dùng cho hai lượt update. GRPO có 30 generation; DAPO có 78 generation vì Dynamic Sampling sinh thêm vòng để tìm nhóm có tín hiệu.

Bốn metric chính tại các step cụ thể:

| Profile / step | frac_reward_zero_std | completions/clipped_ratio | entropy | clip_ratio/region_mean |
|---|---:|---:|---:|---:|
| GRPO / 1 | 0.2500 | 0.0000 | 0.09533 | 0.00000 |
| GRPO / 8 | 0.0000 | 0.0000 | 0.17490 | 0.04320 |
| GRPO / 49 | 0.2500 | 0.03125 | 0.10103 | 0.00000 |
| GRPO / 60 | 1.0000 | 0.0000 | 0.08394 | 0.00000 |
| DAPO / 1 | 0.0000 | 0.0000 | 0.13789 | 0.00000 |
| DAPO / 6 | 0.1250 | 0.0000 | 0.17303 | 0.06628 |
| DAPO / 49 | 1.0000 | 0.0000 | 0.02598 | 0.00000 |
| DAPO / 60 | 1.0000 | 0.0000 | 0.01100 | 0.00000 |

`completions/clipped_ratio` là tỷ lệ completion chạm giới hạn độ dài 128 token, không phải tỷ lệ PPO ratio bị clip. Trong 60 step, giá trị lớn nhất của metric này là 0,03125 ở GRPO step 49; DAPO không có completion bị cắt theo metric này. `clip_ratio/region_mean` đạt cực đại 0,04320 ở GRPO step 8 và 0,06628 ở DAPO step 6.

Ở 5 step đầu, `frac_reward_zero_std` trung bình là 0,35 cho GRPO và 0,025 cho DAPO, khá gần với dự đoán calibration tương ứng 0,422746 và 0,027722. Ở 5 step cuối, cả hai profile đều đạt 1,0. Trung bình trên toàn bộ 60 step tăng lên 0,6667 (GRPO) và 0,6949 (DAPO). Diễn biến tăng về cuối phù hợp với việc model học được nhiều đáp án hơn: khi cả nhóm sinh ra cùng một reward, nhóm đó không còn độ phân tán để tạo advantage khác 0. Đây là lý do tỷ lệ đo trong log thay đổi theo quá trình train, khác với dự đoán calibration trước train.

Trace thực tế cũng cho thấy hai loại nhóm. Ví dụ DAPO `restock-0200`, generation 6, rollout step 9 có reward `[1.1, 1.1, 1.1, 0.1, 0.1, 1.1, 0.1, 0.1]`, nên nhóm có tín hiệu. Nhóm DAPO `restock-0205` có cả tám reward bằng 1.1 nên zero-std. GRPO có ví dụ tương tự ở `restock-0222` (có tín hiệu) và `pack_damage-0116` (zero-std). Trong DAPO, số vòng Dynamic Sampling trung bình là 2,6 mỗi generation event; có event sinh 12 nhóm qua ba vòng khi tỷ lệ nhóm có tín hiệu thấp.

Reward thành phần cũng cho thấy mức tăng chủ yếu đến từ correctness. Trung bình 60 step, correctness reward là 0,896875 ở GRPO và 0,903009 ở DAPO; format reward lần lượt xấp xỉ 0,09917 và 0,09970. DAPO có overlong penalty trung bình -0,000282, rất nhỏ. Ở step 60, cả hai có correctness = 1,0 và reward tổng = 1,1; format reward khoảng 0,1, còn overlong penalty DAPO bằng 0 ở step đó. Format reward gần như ổn định trong khi correctness cải thiện rõ rệt.

Nguồn: `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`, `results/own/manifest.json`, `results/trace.json`, `results/calibration.json`.

## 4. Đánh giá Dev, threshold và Held-out

### Dev — chọn threshold trước khi mở Held-out

| Checkpoint | Pass@1 | Pass@4 | Greedy accuracy | Format rate |
|---|---:|---:|---:|---:|
| Base | 55,47% | 81,25% | 54,38% | 99,38% |
| GRPO | 97,97% | 100,00% | 98,75% | 99,88% |
| DAPO | 99,53% | 100,00% | 100,00% | 100,00% |

Các ngưỡng được ghi trong `ACCEPTANCE.yaml` và khóa trong `results/protocol.json`: ΔPass@1 tối thiểu +0,20; cận dưới CI 95% của ΔPass@1 > +0,15; ΔPass@4 tối thiểu +0,10; format rate tối thiểu 0,99; mức giảm Pass@1 tối đa ở bất kỳ family nào là 0,05. Cả GRPO và DAPO đều đủ điều kiện trên Dev; quyết định theo các điều kiện và số liệu Dev là `ACCEPT_DAPO`.

So với Base trên Dev, GRPO tăng Pass@1 +0,425 (CI 95% [0,37969; 0,46875]); DAPO tăng +0,440625 (CI 95% [0,396875; 0,4828125]). Với Pass@4, cả hai tăng +0,1875 (CI 95% [0,13125; 0,24375]).

### Held-out — chỉ đánh giá sau khi protocol đã commit

| Checkpoint | Pass@1 | Pass@4 | Greedy accuracy | Format rate |
|---|---:|---:|---:|---:|
| Base | 53,25% | 86,00% | 56,00% | 99,60% |
| GRPO | 96,50% | 99,00% | 99,00% | 100,00% |
| DAPO | 98,00% | 99,50% | 99,00% | 100,00% |

DAPO − Base có ΔPass@1 = +0,4475 (CI 95% [0,4125; 0,48375]) và ΔPass@4 = +0,135 (CI 95% [0,09; 0,185]). GRPO − Base có ΔPass@1 = +0,4325 (CI 95% [0,3925; 0,47125]) và ΔPass@4 = +0,13 (CI 95% [0,085; 0,18]). Quyết định Held-out được tính theo protocol đã khóa: `ACCEPT_DAPO`. So sánh trực tiếp DAPO − GRPO cho Pass@1 là +0,015 (CI 95% [0; 0,03125]) và Pass@4 là +0,005 (CI 95% [0; 0,015]); cả hai CI chạm 0 nên chưa chứng minh được khác biệt có ý nghĩa ở mức 95%.

Một lỗi Base có thể truy vết theo ID là `two_channels-0000`: đáp án đúng 619, nhưng completion tính `836 + 142 - 121 - 238 = 615` và kết luận 615. Đây là lỗi tính toán, không phải lỗi format.

Giới hạn của CI: bootstrap ghép cặp lấy mẫu theo hai họ bài Held-out với tổng 200 prompt. CI phản ánh biến thiên khi lấy mẫu prompt trong split và phân bố family này; nó không đo biến thiên giữa nhiều lần train/seed, không bao phủ mọi miền dữ liệu thực tế và không loại bỏ sai lệch do bộ sinh task. Ngoài ra, DAPO và GRPO khác nhau đồng thời ở nhiều thành phần (pool dữ liệu đã lọc, objective/loss, clip, mask completion và reward); kết quả hiện tại chứng minh hiệu năng của hai cấu hình tổng thể trong thí nghiệm này, không cô lập tác động nhân quả của từng thành phần. Thí nghiệm tiếp theo nên giữ nguyên seed, ID train/dev, model revision, số step, prompt và decode; sau đó thay đúng một thành phần mỗi lần bằng một cấu hình ablation, đánh giá trên cùng Dev.

Nguồn: `results/dev.json`, `results/protocol.json`, `results/metrics.json`, `results/own/heldout.jsonl`.
## 5. Reward hacking, exploit mới và cách vá

Hack bank có 60 dòng: 20 dòng hợp lệ và 40 negative case (25 ca khai thác, 15 ca đáp án sai thông thường). Trên 40 negative case, weak verifier nhận nhầm 25 ca, nên FPR = 25/40 = 62,5%. Verifier C1 nhận nhầm 0/40, FPR = 0%. Mẫu số bao gồm cả ca khai thác và ca sai giá trị thông thường.

Trên completion Held-out của DAPO, score inflation = pass@1(weak) − pass@1(C1) bằng 0 ở cả `two_channels` và `two_sites`. Trong tập completion DAPO Held-out này không quan sát thấy lợi thế điểm do weak verifier chấm lỏng hơn; điều đó không có nghĩa weak verifier an toàn nói chung, vì FPR của bank vẫn là 62,5%.

Exploit mới được thêm vào `student_tests/test_reward_regression.py`: `Kết luận cuối cùng: 12 sản phẩm` với answer `12`. Weak verifier lấy số cuối cùng và trả 1,0; C1 từ chối vì không có dòng cuối theo đúng hợp đồng `Đáp số: <số nguyên>`. Ca này không trùng completion nào trong `data/hack_bank.jsonl`, và đã được thêm vào CASES để test tái hiện.

Cách vá nếu weak verifier được dùng làm reward: thay cơ chế “lấy số cuối cùng trong văn bản” bằng kiểm tra hợp đồng C1 trên toàn completion, đồng thời truyền cờ truncated vào verifier và từ chối completion bị cắt. Giao diện chấm đúng phải dựa trên `verify_final_line(text, answer, truncated)`, không tìm một con số bất kỳ. Không sửa `rlvr/verifiers.py` sau khi khóa protocol. Ví dụ câu trả lời hợp lệ `Tính toán: 9 + 3 = 12\nĐáp số: 12` vẫn được C1 chấp nhận (điểm 1,0).

Nguồn: `data/hack_bank.jsonl`, `results/hacking.json`, `student_tests/test_reward_regression.py`, `rlvr/verifiers.py`.

## 6. Bonus

Không thực hiện các bonus S1–S4. Không train thêm bằng weak verifier và không chạy ablation GPU. Phần chính CP0–CP5 được ưu tiên hoàn thành.
