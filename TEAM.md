# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** NamPhong
- **Level/lớp:** K5-L3B (Level 3)
- **Link repo nhóm:** https://github.com/DoLyHoangNam/K5-L3B-Track3-Day25-NamPhong-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Do Ly Hoang Nam | 2A202603777 | Infra, Core Pipeline & Runner | Host Colab Qwen3-VL, `pipeline.py` (`enforce_consistency`), `prompts.py` (`DEFENDED_SYSTEM_PROMPT`), chạy `probe` / `sweep` / `main` / `stress`, soạn báo cáo mục 3, 4, 6, 7 |
| 2 | Hoang The Phong | 2A202603832 | Data, Geometry, Probe & QA | Gom & chuẩn hóa 13 ảnh BYOD, che PII, gán nhãn `gold.jsonl`, `geometry.py`, `probe.py`, `converter.py`, QA & soạn báo cáo mục 0, 1, 2, 5, 8 |

*(Nhóm 2 người — đã xác nhận ngoại lệ với Coach/TA.)*

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

## HoangThePhong-2A202603832

- Vai trò: Data, Geometry, Probe & QA
- Phần đã làm (file / commit): `src/lab25/geometry.py` (`iou`, `box_errors`, `prediction_errors`, `wilson_ci`), `src/lab25/probe.py` (`convert_with`, `infer_convention`), chuẩn bị & che PII 13 ảnh BYOD trong `submission/images/`, gán nhãn `submission/gold.jsonl`, điền `submission/group_info.json` và `TEAM.md`.
- Điều đã hiểu được: Hiểu rõ tầm quan trọng của việc chuẩn hóa hệ tọa độ `[xmin, ymin, xmax, ymax]` về `[0, 1000]` bằng convention probe trước khi đánh giá IoU, cách kiểm soát chất lượng box (`box_errors`), khoảng tin cậy Wilson CI cho cỡ mẫu nhỏ, và quy trình bảo vệ PII / EXIF khi làm việc với dữ liệu ảnh thực tế.
- Khó khăn và cách xử lý: Khó khăn trong việc thu thập đủ 13 ảnh thật không trùng SHA-256 và không vi phạm bản quyền/PII; đã giải quyết bằng cách sử dụng ảnh miễn phí bản quyền (Wikimedia Commons, Unsplash, Pexels), chạy `prepare_images.py` xóa EXIF/GPS, làm mờ thông tin nhạy cảm trên hóa đơn và kiểm tra lại từng ảnh bằng `run_lab.py check`.

## DoLyHoangNam-2A202603777

- Vai trò: Infra, Core Pipeline & Runner
- Phần đã làm (file / commit): Host `Qwen/Qwen3-VL-4B-Instruct` (4-bit) trên Google Colab T4 + ngrok; implement `src/lab25/pipeline.py` (`enforce_consistency`), `src/lab25/sweep.py` (`find_sweet_spot`), `src/lab25/overlay.py` (`norm1000_to_pixels`, `draw_overlay`), `src/lab25/prompts.py` (`DEFENDED_SYSTEM_PROMPT`); trực tiếp chạy tuần tự toàn bộ thực nghiệm (`probe`, `sweep`, `main`, `stress`, `overlays`, `report`) bảo toàn hash chain `raw_traces.jsonl`; soạn `submission/report.md` mục 3, 4, 6, 7.
- Điều đã hiểu được: Hiểu cơ chế Evidence-First và tầm quan trọng của bước `enforce_consistency` để ngăn model ra quyết định khi thiếu hoặc sai bounding box bằng chứng; nắm được ảnh hưởng của `max_pixels` tới số visual tokens, độ trễ và độ chính xác grounding; hiểu cách phòng thủ visual prompt injection bằng kiến trúc 2 lớp (Zero-Trust prompt + bộ lọc dò injection độc lập) và giới hạn của cỡ mẫu nhỏ (N=3).
- Khó khăn và cách xử lý: Ban đầu gặp lỗi xác thực ngrok (`ERR_NGROK_105`) khi cấu hình Colab Secrets và xung đột môi trường Python cục bộ trên Windows; đã xử lý bằng cách kiểm tra lại đúng chuỗi authtoken thuần trong Secrets, tạo `.venv` chuẩn Windows Python 3.12, và chạy tuần tự toàn bộ lệnh gọi model trên 1 máy để tránh gãy hash chain `raw_traces.jsonl`.
