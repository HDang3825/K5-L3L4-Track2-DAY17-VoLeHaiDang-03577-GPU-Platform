# Nhật ký tối ưu GPU · S1

Môi trường đo: Google Colab **Tesla T4** (15 GiB, `sm_75`), **2 vCPU**, Python `3.13.16`, PyTorch `2.14.1+cu130`.  
Kết quả export cuối cùng: `results/s1.json` (từ tag `amp_cl`).

---

## 1. Chẩn đoán nút thắt trước khi sửa (`baseline`)

Chạy `python run.py s1 profile --tag baseline` (`results/s1/profile_baseline_summary.json`) và `python run.py s1 bench --tag baseline`:
- **Số đo baseline:**
  - Train: `812 img/s` (`epoch 12.32s`, `loss_tail_mean = 1.8655`)
  - Infer: `1803 img/s` (`p50 = 3.43 ms`, `p95 = 3.84 ms`, `cold = 0.18s`, `agreement = 1.000`)
- **Từ profiler:**
  - `data_wait_ms = 6.24 ms` (~26% thời gian step) vs `compute_ms = 17.76 ms` (~74%).
  - `Self CPU time total = 1.233s` gấp **~2.65 lần** `Self CUDA time total = 464.6ms`.
- **Nút thắt nhận diện được:**
  1. `BATCH_SIZE = 16` và `INFER_BATCH = 16` quá nhỏ so với T4 15 GiB → overhead launch kernel và vòng lặp Python trên CPU lớn hơn thời gian GPU tính toán.
  2. `NUM_WORKERS = 0`, `DataLoader` tự resize ảnh `32×32 → 64×64` bằng PIL trên 1 luồng CPU ở mỗi `__getitem__` và truyền tensor `float32` không qua `pin_memory`.
  3. `train_one_epoch` gọi `loss.item()` ở mọi step (đồng bộ CPU–GPU liên tục).
  4. Toàn bộ train & inference chạy `fp32`, chưa tận dụng Tensor Cores `fp16` của T4.

---

## 2. Các lượt tối ưu (mỗi lượt đổi một yếu tố)

### Lượt 1 · `batch128`
- **Nút thắt thấy:** Batch 16 khiến CPU tốn nhiều thời gian launch kernel nhỏ và lặp DataLoader, GPU chưa đầy tải.
- **Thay đổi:** Tăng `BATCH_SIZE = 128`, `INFER_BATCH = 128`.
- **Kết quả trước → sau:**
  - Train: `812 → 1545 img/s` (**1.90×**, `12.32s → 6.47s`, `loss_tail = 1.7586`)
  - Infer: `1803 → 2610 img/s` (**1.45×**, `p50: 3.43 → 8.50 ms`, `p95: 3.84 → 8.58 ms`, `cold = 0.23s`, `agreement = 1.000`)
- **Giải thích:** Giảm 8 lần số lần launch kernel và số bước lặp Python mỗi epoch nên throughput tăng rõ; đồng thời mỗi batch xử lý nhiều ảnh hơn nên latency p50/p95 từng batch tăng lên (~8.5 ms).

### Lượt 2 · `workers8` *(thay đổi không giúp ích)*
- **Nút thắt thấy:** Sau `batch128`, DataLoader vẫn chạy `NUM_WORKERS = 0` trên main thread nên muốn thử dùng nhiều worker để load/resize ảnh song song.
- **Thay đổi:** Đặt `NUM_WORKERS = 8`.
- **Kết quả trước → sau:**
  - Train: `1545 → 1736 img/s` (tăng nhẹ lên 2.14× so với baseline, `epoch 5.76s`, `loss_tail = 1.7210`)
  - **Infer:** `2610 → 1935 img/s` (**tụt từ 1.45× xuống 1.07×**), `p95` vọt từ `8.58 ms → 47.82 ms`, `cold` tăng từ `0.23s → 0.92s`, `agreement = 1.000`.
- **Giải thích vì sao không giúp ích:** Máy Colab chỉ có **2 vCPU** (PyTorch cũng cảnh báo `suggested max number of worker is 2`). Tạo tới 8 process worker trên 2 core gây tranh chấp CPU, context-switching và overhead IPC/spawn rất nặng — đặc biệt ở pha inference vốn ngắn, làm `cold` tăng 4 lần và `p95` tăng hơn 5 lần.

### Lượt 3 · `workers2_pin`
- **Nút thắt thấy:** `NUM_WORKERS = 8` quá tải so với 2 vCPU; ngoài ra DataLoader chưa bật `pin_memory`, chưa truyền `non_blocking=True` và vòng train vẫn gọi `loss.item()` đồng bộ CPU–GPU ở mọi step.
- **Thay đổi:** Hạ `NUM_WORKERS = 2` (khớp 2 vCPU), bật `pin_memory=True`, `persistent_workers=True`, dùng `non_blocking=True`, `opt.zero_grad(set_to_none=True)` và bỏ `loss.item()` ở từng step (chỉ `.detach()` và ép float cuối epoch).
- **Kết quả trước → sau:**
  - Train: `1545` (batch128) → `2416 img/s` (**2.98×** so với baseline, `epoch 4.14s`, `loss_tail = 1.7819`)
  - Infer: `2506 img/s` (1.39×, `p50 = 12.28 ms`, `p95 = 30.98 ms`, `cold = 0.38s`, `agreement = 1.000`)
- **Giải thích:** Bỏ sync CPU–GPU theo từng step cùng với `pin_memory` + 2 worker vừa khít 2 vCPU giúp train tăng gần 3×. Tuy nhiên infer vẫn bị nghẽn ở chỗ 2 vCPU phải chạy `PIL.resize(64×64)` + `ToTensor` + `Normalize` trên CPU và copy `float32` `64×64` qua PCIe.

### Lượt 4 · `gpu_preproc`
- **Nút thắt thấy:** Infer bị chặn bởi tiền xử lý PIL trên 2 vCPU và băng thông PCIe cho tensor `float32` `64×64`.
- **Thay đổi:** Chuyển `resize((64, 64))` (`F.interpolate(..., mode="bilinear")`) và `normalize` lên GPU; `Dataset` chỉ trả về tensor `uint8` `[3, 32, 32]` (nhỏ hơn 16 lần so với `float32` `64×64` khi truyền qua PCIe).
- **Kết quả trước → sau:**
  - Train: `2416 → 2630 img/s` (**3.24×**, `epoch 3.80s`, `loss_tail = 1.7443`)
  - **Infer:** `2506 → 11252 img/s` (**6.24×** so với baseline!), `p50 = 9.58 ms`, `p95 = 9.86 ms`, `cold = 0.26s`, `agreement = 0.9975` (≥ 0.98).
- **Giải thích:** Giải phóng hoàn toàn nút thắt PIL/CPU ở cả DataLoader và truyền dữ liệu PCIe, khiến throughput infer nhảy vọt hơn 4 lần so với `workers2_pin` và `p95` giảm từ `30.98 ms` xuống `9.86 ms`.

### Lượt 5 · `amp_cl` *(lượt được chọn export)*
- **Nút thắt thấy:** Sau khi hết nghẽn dữ liệu, phần tính toán trên GPU vẫn chạy `fp32` và layout `NCHW` mặc định, chưa dùng Tensor Cores `fp16` của T4.
- **Thay đổi:** Bật `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` cho train, chuyển model inference sang `fp16` (`model.half()`) và memory format `torch.channels_last`.
- **Kết quả trước → sau:**
  - Train: `2630 → 3933 img/s` (**4.84×**, `epoch 2.54s`, `loss_tail = 1.7352` — tốt hơn baseline `1.8655`)
  - Infer: `11252 → 15567 img/s` (**8.63×**), `p50 = 5.11 ms`, `p95 = 8.70 ms`, `cold = 0.44s`, `agreement = 0.996` (≥ 0.98).
- **Giải thích:** Tensor Cores FP16 kết hợp `channels_last` tối ưu phép tích chập của ResNet-18 trên Tesla T4, vừa tăng mạnh throughput cả train lẫn infer, vừa giữ `agreement = 0.996` và `loss_tail` thấp hơn baseline.
