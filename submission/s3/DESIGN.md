# Thiết kế scale 100× · LogiX-VN Parcel Vision Classifier

> Tệp máy kiểm thông số: [design.yaml](design.yaml) · Manifest: [manifests/](manifests/)  
> Số liệu dẫn nguồn trực tiếp từ [results/s1.json](../../results/s1.json) và [results/s2.json](../../results/s2.json).

---

## 1. Ứng dụng và tải

- **Người dùng & luồng đi 1 request:** Camera tại các trạm phân loại LogiX-VN chụp ảnh kiện hàng (`32×32` hoặc crop `64×64` kèm `parcel_id`) → gửi qua `gateway-ingest` → qua tầng `cpu-preprocess-router` kiểm tra định dạng/chất lượng ảnh & định tuyến đều → đưa vào hàng đợi micro-batch tới `resnet18-infer` trên GPU → trả nhãn cổng gạt (`0..9`) về PLC điều khiển băng chuyền.
- **Giả định tải (1× → 100×):**
  - 1× tương ứng 1 trạm phân loại có 1 băng chuyền chạy ở cao điểm ~`20 kiện/giây`.
  - **100× = 100 trạm toàn quốc** đồng loạt vào khung giờ cao điểm (18:00–21:00 gom đơn sàn TMĐT): **$\lambda_{\text{peak}} = 2000\text{ req/s}$**.
  - Hệ số `peak_to_avg = 4.0` → tải trung bình ngày $\lambda_{\text{avg}} = 500\text{ req/s}$ (~**43.2 triệu kiện/ngày**).
  - **SLO `p95 <= 120 ms`:** Băng chuyền chạy `1.5 m/s`, khoảng cách từ camera đến cổng gạt ~`0.3 m` (~`200 ms`), trừ hao thời gian truyền PLC nội bộ nên dịch vụ AI phải trả kết quả trong `<= 120 ms` ở phân vị 95%.

---

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào

- **Tiền xử lý ảnh & định tuyến (CPU-bound / IO-bound):**
  - Từ **S1 (`profile_baseline`)**: nếu để CPU chạy PIL resize + chuẩn hóa từng ảnh và truyền `float32` qua PCIe, 2 vCPU bị nghẽn nặng (`infer` chỉ đạt `2506 img/s`, `p95 = 30.98 ms`). Khi đẩy resize + normalize lên GPU và chỉ truyền `uint8` (`gpu_preproc`), throughput tăng lên `11,252 img/s`.
  - Từ **S2 (`scale_w1_processes.json`, `matrix.json`)**: code Python thuần chạy đa process bị Amdahl **`s ≈ 0.53`** (trần ~1.90× do overhead spawn/IPC), trong khi thư viện C nhả GIL (`w2 threads: 4.82×`) và tác vụ chờ IO (`w3 async: 8.02×`, `w3 threads: 9.05×`) scale rất tốt. Vì vậy tầng gateway phải dùng **async IO**, còn tầng CPU tiền xử lý phải dùng **thư viện C/C++** (libjpeg-turbo) trong pool worker dài hạn, không spawn process theo request.
- **Suy luận mô hình (GPU-bound):**
  - Từ **S1 (`results/s1.json`, `amp_cl` trên Tesla T4)**: `X_gpu_img_s = 15,567.16 img/s` ở `batch = 128`, `p50 = 5.11 ms`, `p95 = 8.70 ms`, `T_cold_s = 0.4439 s`.
  - Tuy nhiên, nếu dùng autoscaler theo CPU như **S2 (`policy_cpu`)**, vì worker chờ queue/GPU và IO chỉ dùng ~15% CPU nên `policy_cpu` không scale up và làm **`p95_wait = 192.0 s`**, trong khi **`policy_queue` giữ `p95_wait = 2.0 s`**.

---

## 3. Sizing (theo `design.yaml`)

Áp dụng công thức $\text{replicas} = \lceil \frac{\lambda \cdot \text{share}}{X \cdot \rho} \rceil$ và định luật Little $L = \lambda W$ với $\lambda_{\text{peak}} = 2000\text{ req/s}$:

| Tầng | Bound | $X$ (req/s/replica) | $\rho$ | `replicas_peak` | `replicas_min` | $W$ (s) | $L = \lambda W$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `gateway-ingest` | `io` | `800` | `0.70` | $\lceil 2000 / 560 \rceil = \mathbf{4}$ | `2` | `0.015` | `30.0` |
| `cpu-preprocess-router` | `cpu` | `500` | `0.75` | $\lceil 2000 / 375 \rceil = \mathbf{6}$ | `2` | `0.012` | `24.0` |
| `resnet18-infer` | `gpu` | `1200` | `0.70` | $\lceil 2000 / 840 \rceil = \mathbf{3}$ | `1` | `0.025` | `50.0` |

- **Giải thích chọn $X = 1200\text{ req/s}$ cho `resnet18-infer`:** Dù T4 offline đạt `15,567 img/s` ở batch 128 khép kín, trong production có thêm độ trễ mạng, dynamic batching (giới hạn `max_batch_wait_ms = 10 ms` để giữ SLO `120 ms`) và không thể dồn 100% ảnh vào 1 batch lớn từ 100 trạm tách rời. Chốt `1200 req/s/GPU` giúp mỗi GPU xử lý batch ~`16–32` trong `< 25 ms` với biên an toàn cao.
- **Headroom cho cold start ($\lambda \cdot T_{\text{cold}}$):**
  - Ở mức model warmup đo từ S1: `T_cold_s = 0.4439 s` → lượng request đến trong lúc warmup là $2000 \times 0.4439 \approx 888$ ảnh (nhỏ hơn dung lượng đệm của 1 GPU dự phòng từ $\rho = 0.7$).
  - Ở mức pod thật trên K8s (khởi tạo container + load weight từ object storage mất ~12–15 s): ta đặt `replicas_min = 1` và target $\rho = 0.7$ (dư 30% công suất ≈ `1080 req/s` ở peak) để hấp thụ tải trong lúc pod mới đang khởi động.

---

## 4. Kiến trúc

```mermaid
flowchart LR
  C["100 Trạm Camera<br/>(λ_peak = 2000 req/s)"] --> GW["gateway-ingest<br/>Deployment · async IO<br/>2..4 pods (scale: concurrency)"]
  GW --> Q1["Queue / Router<br/>hash(parcel_id)"]
  Q1 --> PRE["cpu-preprocess-router<br/>Deployment · C-ext decode<br/>2..6 pods (scale: queue_depth)"]
  PRE --> Q2["Dynamic Batch Queue<br/>(max_wait 10 ms, batch 32-64)"]
  Q2 --> GPU["resnet18-infer<br/>Deployment · Tesla T4 FP16<br/>1..3 pods (scale: queue_depth)"]
  GPU --> PLC["Kết quả nhãn → Cổng gạt (< 120 ms)"]
```

- **Vì sao không scale theo CPU ở tầng `resnet18-infer` và `gateway-ingest`:** Kết quả S2 (`policy_cpu` đạt `p95_wait = 192.0 s` vs `policy_queue` đạt `2.0 s`) chứng minh rằng các worker chờ IO/queue và GPU kernel không đẩy CPU utilization lên ngưỡng 60% của HPA mặc định. Phải scale theo **`queue_depth`** (qua KEDA) ở tầng preprocess/GPU và **`concurrency`** ở gateway.

---

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

- **Loại & số lượng:** **NVIDIA Tesla T4 (16 GiB VRAM)**, tối thiểu **1 GPU** (ban đêm/thấp điểm) và tối đa **3 GPU** ở giờ cao điểm (`nvidia.com/gpu: 1` per pod).
- **Chế độ chia sẻ (`dedicated`):** Chọn **1 GPU riêng cho mỗi pod** thay vì time-slicing hay MPS vì:
  1. Ở cao điểm 1 GPU gánh `1200 req/s` (~70% target) với SLO `p95 <= 120 ms`; dùng time-slicing gây context switch và đẩy tail latency vượt SLO.
  2. T4 kiến trúc Turing (`sm_75`) không hỗ trợ MIG (MIG chỉ có từ Ampere A100/A30 trở lên).
- **Quota giữa các team (Kueue):** Nếu dùng chung cụm GPU với team Training/R&D, cấu hình Kueue `ClusterQueue` đặt **quota đảm bảo (guaranteed)** `3 GPU` cho namespace `logix-prod-infer` với `Borrowing` tắt hoặc ưu tiên `PriorityClass` cao hơn job batch training (preemptible) để đảm bảo giờ cao điểm luôn đủ 3 T4.

---

## 6. Manifest (`submission/s3/manifests/`)

Gồm 3 file manifest cho cụm Kubernetes:
1. [01-resnet-infer-deployment.yaml](manifests/01-resnet-infer-deployment.yaml): `Deployment` cho `resnet18-infer` với `nvidia.com/gpu: 1` (số nguyên), chạy FP16 + `channels_last`, và **`readinessProbe`** gọi `/readyz` (chỉ pass sau khi load model & chạy 1 batch warmup xong).
2. [02-resnet-infer-service-keda.yaml](manifests/02-resnet-infer-service-keda.yaml): `Service` ClusterIP + `ScaledObject` (KEDA) scale `1..3` replica theo `queue_depth`.
3. [03-gateway-preprocess-deployment.yaml](manifests/03-gateway-preprocess-deployment.yaml): `Deployment` + `Service` cho `gateway-ingest` (`2..4` pods) và `cpu-preprocess-router` (`2..6` pods).

---

## 7. Khi nó hỏng (3 tình huống riêng của LogiX-VN)

1. **Skew shard theo mã kho (`HCM` chiếm ~45% lưu lượng):**
   - *Phát hiện:* Metric `queue_depth_per_shard` lệch > 1.25× (từ S2 `shard.py`) hoặc `p95` của một partition > 80 ms.
   - *Phản ứng:* Định tuyến/chia shard theo `parcel_id` đầy đủ (`depot-route-sequence`) bằng hash tất định (`blake2b`), không chia theo mã kho.
2. **Dynamic batcher chờ gom batch lớn khi tải vừa, làm trễ vượt SLO 120 ms:**
   - *Phát hiện:* Prometheus alert `batch_wait_ms_p95 > 15 ms` hoặc `end_to_end_p95_ms > 90 ms`.
   - *Phản ứng:* Giới hạn `max_batch_wait_ms = 10 ms` và hạ ngưỡng batch động xuống 32–64 khi `RPS/replica < 600`.
3. **Pod GPU mới scale-out báo Ready trước khi load xong weight FP16 hoặc warmup CUDA:**
   - *Phát hiện:* `infer_5xx_rate > 0.5%` hoặc `cold_start_duration_s` tăng đột biến ngay sau sự kiện scale-out.
   - *Phản ứng:* Bắt buộc `readinessProbe` `/readyz` chỉ trả 200 OK sau khi load weight + warmup xong 1 batch; giữ `replicas_min = 1` và pre-pull image trên node.

---

## 8. Chi phí và phương án rẻ hơn

- **Đơn giá tham chiếu:** GPU Tesla T4 on-demand `$0.35 / GPU-hour`.
- **GPU-giờ/ngày:**
  - Mức tối thiểu (1 GPU chạy 24h): `1 × 24 = 24.0 GPU-giờ/ngày` (`$8.40/ngày`).
  - Mức thực tế có cao điểm (3 GPU trong 4h cao điểm + 1 GPU trong 20h còn lại): `3×4 + 1×20 = 32.0 GPU-giờ/ngày` (`$11.20/ngày`).
- **Chi phí trên 1,000 request:** Với `43.2M` request/ngày (`43,200` nghìn request), chi phí GPU = `$11.20 / 43,200 ≈ $0.00026 / 1,000 request`.
- **Phương án rẻ hơn & cái giá phải trả:**
  - Dùng **2 Spot/Preemptible T4** cho phần scale-out (`replicas 2..3`) kết hợp **1 On-Demand T4** (`replicas_min = 1`): giá Spot T4 giảm ~60–70% (`~$0.11/giờ`), giảm tổng tiền GPU ngày từ `$11.20` xuống `~$9.28/ngày`.
  - **Cái giá phải trả:** Node Spot có thể bị cloud thu hồi đột ngột trong giờ cao điểm; khi mất 1 pod, cụm tạm giảm còn 2 T4 (~1680 req/s) và phải chờ ~15s kéo/khởi động pod thay thế, khiến `p95` có thể chạm hoặc vượt SLO 120 ms trong vài chục giây chuyển tiếp.
