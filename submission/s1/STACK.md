# Stack GPU · S1

Dựa trên kết quả đo môi trường trong `results/env.json` (Google Colab):

## Chuỗi từ phần cứng đến framework

```text
Hardware:   NVIDIA Tesla T4 (15360 MiB VRAM, kiến trúc Turing, Compute Capability 7.5 / sm_75, có Tensor Cores FP16)
            Host: x86_64, 2 vCPU, Linux 6.6.159+
   ↓
Driver:     NVIDIA Driver 580.82.07
   ↓
CUDA:       CUDA Runtime 13.0 (đi kèm PyTorch build cu130)
   ↓
Thư viện:   cuDNN 92800
   ↓
Framework:  PyTorch 2.14.1+cu130 (Python 3.13.16)
```

## Trả lời hai câu hỏi về tương thích stack

1. **Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?**
   - PyTorch sẽ báo lỗi khi khởi tạo CUDA (ví dụ: `CUDA driver version is insufficient for CUDA runtime version` hoặc `torch.cuda.is_available()` trả về `False` / lỗi runtime khi gọi `.to("cuda")`).
   - Lỗi nằm ở **ranh giới giữa CUDA Runtime (nằm trong wheel PyTorch) và NVIDIA Driver (trên máy host)**: mỗi phiên bản CUDA Runtime yêu cầu một phiên bản driver tối thiểu để nói chuyện với GPU; driver cũ hơn sẽ không hiểu các API/lệnh mà CUDA Runtime mới gọi xuống.

2. **Một image chỉ build cho `sm_90` chạy trên GPU của mình (`Tesla T4`, `sm_75`) sẽ ra sao?**
   - Chương trình sẽ gặp lỗi kiểu `CUDA error: no kernel image is available for execution on the device` (hoặc PyTorch báo GPU có compute capability `7.5` không được bản build hỗ trợ).
   - Lý do: `sm_90` (kiến trúc Hopper, compute capability 9.0) biên dịch sẵn mã máy (SASS) cho thế hệ GPU mới hơn. Nếu image chỉ chứa SASS cho `sm_90` mà không kèm PTX để JIT compile lại cho kiến trúc cũ hơn, Tesla T4 (`sm_75`) sẽ không thể thực thi kernel đó.
