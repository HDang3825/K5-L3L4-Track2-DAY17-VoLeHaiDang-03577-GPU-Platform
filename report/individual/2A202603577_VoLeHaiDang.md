# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Võ Lê Hải Đăng
- MSSV: 2A202603577
- Lớp: l3a
- Email: 910volehaidang2019@gmail.com
- Link repo bài nộp: https://github.com/HDang3825/K5-L3L4-Track2-DAY17-VoLeHaiDang-03577-GPU-Platform
- Ngày học Day17 theo lịch lớp: 01/12/2026
- Môi trường S1 và laptop S2:
  - S1: Google Colab · NVIDIA Tesla T4 (15360 MiB, `sm_75`), Driver `580.82.07`, CUDA `13.0`, PyTorch `2.14.1+cu130`, 2 vCPU ([env.json](../../results/env.json))
  - S2 & S3: Laptop Windows 10, `cpu_count = 8`, Python `3.11.4` ([local.json](../../results/local.json))
- Nguồn S1: Đo trực tiếp trên GPU Tesla T4 thật (Google Colab), không dùng fixture dự phòng.

## 2. Tóm tắt cách làm

Bài thực hành đi tuần tự qua 5 checkpoint (CP1–CP5):
- **CP1:** Khai báo `submission/student.txt` (`2A202603577`), kiểm tra môi trường GPU (`env.json`) và laptop (`local.json`).
- **CP2 (S1):** Profile baseline (`data_wait_ms = 6.24 ms`, `compute_ms = 17.76 ms`, Self CPU gấp ~2.65× Self CUDA), tối ưu từng yếu tố trong [lab/s1/pipeline.py](../../lab/s1/pipeline.py) qua 5 tag (`batch128`, `workers8`, `workers2_pin`, `gpu_preproc`, `amp_cl`), đẩy inference từ `1803` lên `15,567 img/s` (8.63×).
- **CP3–CP4 (S2):** Lưu và commit dự đoán trước khi đo `matrix`, sửa lỗi `spawn` và `pickle` trong [demo_spawn.py](../../lab/s2/demo_spawn.py) & [executors.py](../../lab/s2/executors.py), đo scaling Amdahl (`s ≈ 0.53`), sửa shard trong [shard.py](../../lab/s2/shard.py) (`imbalance = 1.03×`), viết `policy_queue` trong [policy.py](../../lab/s2/policy.py) giảm cost từ `41,471.4` xuống `517.0`.
- **CP5 (S3):** Thiết kế scale 100× cho **LogiX-VN Parcel Vision Classifier** (`λ_peak = 2000 req/s`, SLO `p95 <= 120 ms`) gồm 3 tầng (`gateway-ingest`, `cpu-preprocess-router`, `resnet18-infer`) dùng số liệu thật từ S1/S2.

Đã hoàn thành **14/14** mốc trên `python run.py status` và **67/67** điểm script công khai.

## 3. Kết quả và bằng chứng

### S1 — GPU

- Phân tích stack & tương thích: [STACK.md](../../submission/s1/STACK.md)
- Nhật ký tối ưu & giải thích thay đổi không giúp ích (`workers8`): [OPTIMISE.md](../../submission/s1/OPTIMISE.md)
- Kết quả export: [s1.json](../../results/s1.json) (từ tag `amp_cl`: `X_gpu_img_s = 15567.16`, `p50 = 5.11 ms`, `p95 = 8.70 ms`, `T_cold_s = 0.4439 s`, `agreement = 0.996`)
- Raw benchmark & profile:
  - Baseline: [bench_baseline.json](../../results/s1/bench_baseline.json), [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)
  - Các lượt tối ưu: [bench_batch128.json](../../results/s1/bench_batch128.json), [bench_workers8.json](../../results/s1/bench_workers8.json), [bench_workers2_pin.json](../../results/s1/bench_workers2_pin.json), [bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json), [bench_amp_cl.json](../../results/s1/bench_amp_cl.json)

### S2 — Cụm worker

- Dự đoán ban đầu (lưu & commit trước khi chạy `matrix`): [predictions.yaml](../../submission/s2/predictions.yaml)
- Phân tích đối chiếu dự đoán, Amdahl và policy: [FINDINGS.md](../../submission/s2/FINDINGS.md)
- Kết quả export: [s2.json](../../results/s2.json)
- Bằng chứng thành phần:
  - Matrix 12/12 ô: [matrix.json](../../results/s2/matrix.json)
  - Amdahl W1 (`processes`, `n = 1, 2, 4, 8`): [scale_w1_processes.json](../../results/s2/scale_w1_processes.json)
  - Shard (`6000/6000` đúng 1 lần, `imbalance = 1.03×`): [shard.json](../../results/s2/shard.json)
  - Autoscale (`policy_cpu` vs `policy_queue`): [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json)

### S3 — Thiết kế scale

- Ứng dụng chọn: **LogiX-VN Parcel Vision Classifier (100× Scale)**
- Thông số kiểm tra tự động: [design.yaml](../../submission/s3/design.yaml) (`22/22` checks pass)
- Tài liệu thiết kế trả lời đủ 8 câu hỏi: [DESIGN.md](../../submission/s3/DESIGN.md)
- Manifest Kubernetes (`submission/s3/manifests/`):
  - [01-resnet-infer-deployment.yaml](../../submission/s3/manifests/01-resnet-infer-deployment.yaml)
  - [02-resnet-infer-service-keda.yaml](../../submission/s3/manifests/02-resnet-infer-service-keda.yaml)
  - [03-gateway-preprocess-deployment.yaml](../../submission/s3/manifests/03-gateway-preprocess-deployment.yaml)

## 4. Quyết định kỹ thuật

- **Đẩy resize/normalize lên GPU (`gpu_preproc`) + FP16 AMP & `channels_last` (`amp_cl`):** Thay vì tăng `num_workers = 8` trên máy 2 vCPU (làm infer tụt từ `2610 → 1935 img/s`, `p95` vọt lên `47.82 ms`), chuyển tiền xử lý lên GPU giúp gửi `uint8` `[3, 32, 32]` nhỏ hơn 16× qua PCIe, kết hợp FP16 Tensor Cores trên T4 đưa infer lên `15,567 img/s`.
- **Autoscale theo hàng đợi (`policy_queue`) thay vì CPU (`policy_cpu`):** Vì worker IO-bound ở S2 chỉ dùng tối đa `15%` CPU, `policy_cpu` không scale up (`p95_wait = 192.0 s`, `cost = 41,471.4`). `policy_queue` dựa trên `waiting + running` và tính đến `starting` + cooldown theo `cold_s`, giữ `p95_wait = 2.0 s` (`cost = 517.0`).
- **Con số sẵn sàng bảo vệ khi vấn đáp:** `X_gpu_img_s = 15,567.16 img/s` (đơn vị ảnh/giây) đo trực tiếp từ `bench_amp_cl.json` trên Tesla T4 ở `batch = 128`, `p95 = 8.70 ms`. Khi đưa vào thiết kế S3 có dynamic batching + mạng với SLO `120 ms`, hạ mức `per_replica_rps` xuống `1200 img/s` (`ρ = 0.7`, cần `3` GPU ở `λ_peak = 2000 req/s`); nếu tải peak tăng gấp đôi lên `4000 req/s` thì số GPU peak tăng lên `⌈4000 / 840⌉ = 5` GPU.

## 5. Khó khăn và cách xử lý

- **Trên Colab (2 vCPU):** Đặt `NUM_WORKERS = 8` gây cảnh báo quá số worker khuyến nghị và làm suy giảm hiệu năng infer mạnh (`p95 = 47.82 ms`). Xử lý bằng cách hạ `NUM_WORKERS = 2` và chuyển resize/normalize lên GPU.
- **Trên Windows (`spawn`):** `demo_spawn.py` và `executors.py` (`lambda`) lỗi `BrokenProcessPool` / `AttributeError` khi chạy `spawn` vì process con import lại module và yêu cầu hàm picklable. Xử lý bằng `if __name__ == "__main__":` và hàm top-level `_call`.
- **Chia shard (`shard.py`):** `hash()` thay đổi theo `PYTHONHASHSEED` giữa các process `spawn` và chia theo mã kho bị lệch `HCM`. Xử lý bằng `hashlib.blake2b` trên toàn bộ `parcel_id`.

## 6. Tự đánh giá

- `python run.py s3 check`: **22/22 checks pass**
- `python run.py status`: **14/14**
- `python run.py grade`: **67/67 điểm script công khai** (đây là ước tính phần script; còn **33 điểm** do TA chấm nội dung phân tích, thiết kế S3 và vấn đáp 2 phút, cộng tối đa 10 điểm bonus nếu làm).
- **Sử dụng công cụ AI:** Có sử dụng trợ lý AI để hỗ trợ đọc lỗi, gợi ý tối ưu `pipeline.py`, cài đặt `executors.py`/`shard.py`/`policy_queue`, đối chiếu công thức sizing S3 và cấu trúc tài liệu; mọi số đo trong `results/` đều được chạy thật trên Google Colab T4 và laptop Windows.

## 7. Tài liệu tham khảo

- Tài liệu hướng dẫn nội bộ trong repo: `README.md`, `docs/s1-gpu.md`, `docs/s2-cluster.md`, `docs/s3-design.md`, `CHECKPOINTS.md`, `RUBRIC.md`.
