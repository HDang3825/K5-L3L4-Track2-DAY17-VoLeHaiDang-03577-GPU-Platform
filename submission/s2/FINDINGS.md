# Kết quả và phân tích · S2

Môi trường đo: Laptop Windows 10, `cpu_count = 8`, Python `3.11.4`, start method `spawn` (`results/local.json`).  
Tổng hợp kết quả đã export: `results/s2.json`.

---

## 1. Dự đoán vs Số đo (`n_workers = 8`)

Nguồn: `submission/s2/predictions.yaml` (lưu trước khi đo) và `results/s2/matrix.json`.

| Workload | Mode | Dự đoán | Số đo thực tế | Thời gian (s) | Nhận xét / Giải thích ô sai |
|---|---|---:|---:|---:|---|
| **W1** (Python thuần) | `threads` | `1.0×` | `1.04×` | `2.10s` | **Khớp:** GIL khóa bytecode Python thuần nên không tăng tốc. |
| **W1** (Python thuần) | `processes` | `4.0×` | **`1.78×`** | `1.23s` | **Đoán cao hơn thực tế:** Job tuần tự chỉ `2.19s`; trên Windows `spawn` tạo 8 process mới + import/pickle tốn đáng kể thời gian cố định, đồng thời CPU 8 luồng (4 nhân vật lý + HT) không scale tuyến tính lên 8× cho tác vụ ngắn. |
| **W1** (Python thuần) | `async` | `1.0×` | `1.02×` | `2.16s` | **Khớp:** Chạy 1 event loop đơn luồng, không nhường CPU. |
| **W2** (`sha256` C) | `threads` | `5.0×` | `4.82×` | `0.35s` | **Rất sát:** `sha256` nhả GIL trong thư viện C và không tốn overhead `spawn`. |
| **W2** (`sha256` C) | `processes` | `4.0×` | **`1.91×`** | `0.88s` | **Đoán cao hơn thực tế:** Thời gian tuần tự chỉ `1.67s`, nên chi phí khởi tạo 8 process `spawn` trên Windows chiếm tỷ trọng lớn (~0.5s+), làm `processes` chậm hơn nhiều so với `threads` (`0.35s`). |
| **W2** (`sha256` C) | `async` | `1.0×` | `1.05×` | `1.60s` | **Khớp:** Tác vụ CPU đồng bộ chạy nối tiếp trên 1 luồng. |
| **W3** (IO local 60 ms) | `threads` | `7.0×` | `9.05×` | `0.82s` | **Hơi vượt dự đoán:** Cả 8 thread đều nhả GIL khi chờ socket nên gửi đồng thời 8 request (tuần tự `7.40s` → `0.82s`). |
| **W3** (IO local 60 ms) | `processes` | `6.0×` | `5.81×` | `1.27s` | **Khớp:** Song song IO tốt nhưng chậm hơn `threads`/`async` ~0.4s do overhead `spawn` 8 process. |
| **W3** (IO local 60 ms) | `async` | `8.0×` | `8.02×` | `0.92s` | **Trùng khớp:** `asyncio.Semaphore(8)` giữ tối đa 8 request đồng thời với overhead rất nhỏ. |

---

## 2. Đường cong scaling W1 và Định luật Amdahl

Nguồn: `results/s2/scale_w1_processes.json` (`w1`, `processes`, `n = 1, 2, 4, 8`):

| `n` | Thời gian (s) | Speed-up $S(n)$ | Hiệu suất $S(n)/n$ |
|---:|---:|---:|---:|
| 1 | `2.42s` | `1.00×` | `100%` |
| 2 | `1.77s` | `1.37×` | `68%` |
| 4 | `1.51s` | `1.61×` | `40%` |
| 8 | `1.51s` | `1.60×` | `20%` |

- Fit định luật Amdahl $S(n) = \frac{1}{s + (1 - s)/n}$ theo bình phương tối thiểu trên 4 điểm đo cho **`s ≈ 0.53`** (trần speed-up lý thuyết $1/s \approx 1.90\times$).
- **Ý nghĩa:** Khoảng ~53% thời gian thực thi hành xử như phần không song song được (chủ yếu là chi phí khởi động `spawn` trên Windows, import module ở các process con, pickle/IPC cho bài toán chỉ dài `2.42s`, cộng với giới hạn nhân vật lý khi tăng từ 4 lên 8 process nên `n=8` không nhanh hơn `n=4`).

---

## 3. Chia dữ liệu (`shard`) và So sánh hai chính sách Autoscale

### Bậc 5 · Shard (`results/s2/shard.json`)
- Starter ban đầu bị **2 lỗi**: (1) dùng `hash(key)` thay đổi ngẫu nhiên theo `PYTHONHASHSEED` ở mỗi process `spawn` → `2056` trùng và `564` mất; (2) chia theo mã kho (`HCM` chiếm 9/20 tổng kiện) → `imbalance = 1.84×`.
- Sau khi sửa trong `lab/s2/shard.py` (dùng toàn bộ `parcel_id` làm key và băm tất định bằng `hashlib.blake2b`): **`processed_once = 6000/6000`**, `duplicates = 0`, `missing = 0`, **`imbalance = 1.03×`** (≤ 1.25).

### Bậc 6 · So sánh `policy_cpu` vs `policy_queue` (`seed = 1645`, `cold_s = 0.44s`, `2181` request)

| Chỉ số | `policy_cpu` (`autoscale_cpu_sim.json`) | `policy_queue` (`autoscale_queue_sim.json`) |
|---|---:|---:|
| `p95_wait_s` | `192.0 s` | **`2.0 s`** |
| `slo_violation_rate` (> 2s) | `95.7%` | **`0.46%`** |
| `worker_seconds` | `275.0` | `515.0` |
| `late_task_seconds` | `205,982.0` | **`10.0`** |
| `scale_changes` | `0` | `9` |
| **Tổng chi phí (`cost`)** | **`41,471.4`** | **`517.0`** |

- **Giải thích:** Tác vụ ở đây là IO-bound: ngay cả khi 1 worker chạy 100% công suất, CPU trung bình chỉ ở mức **15%** (`CPU_PER_BUSY = 0.15`), thấp hơn nhiều so với target `60%` của `policy_cpu`. Do đó `policy_cpu` không bao giờ scale up (`scale_changes = 0`), để hàng đợi phình tới `1583` task và `p95_wait` lên `192 s`.
- Ngược lại, `policy_queue` tính số worker theo `running` + lượng `waiting` cần xả trong `DECIDE_EVERY = 5s`, tính đúng các worker `starting` và giữ cooldown theo `cold_s`, giúp giữ `p95_wait = 2.0s` đúng SLO và giảm tổng chi phí từ `41,471.4` xuống **`517.0`** (giảm ~80×).
