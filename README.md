# Human Pose Estimation

So sánh **SimpleBaseline ResNet-50 (CNN), ViTPose-B (Transformer) và TokenPose-B (hybrid)** trên subset COCO 2017 cố định. Mã so sánh và kết quả đã công bố nằm trong [notebook v4](notebooks/Human_Pose_Estimation_Comparison_v4.ipynb). Có thêm [notebook TokenPose-B riêng](notebooks/TokenPose_B.ipynb) để khởi chạy lại sau sửa lỗi optimizer.

**Hai model đã có kết quả hợp lệ: SimpleBaseline và ViTPose-B.** TokenPose được giữ trong mã và log để chẩn đoán lượt train thất bại; không coi đó là kết quả so sánh hợp lệ.

## Kết quả thực nghiệm

| Model | Best epoch | AP — GT bbox | AP — YOLO bbox |
|---|---:|---:|---:|
| SimpleBaseline ResNet-50 | 47 | 68.54 | 62.87 |
| ViTPose-B | 31 | 71.19 | 65.21 |
| TokenPose-B | — | Lượt train thất bại | Chưa đánh giá hợp lệ |

AP trong bảng dùng thang 0–100; JSON lưu thang 0–1. Đây là **validation trên 2.346 ảnh / 6.352 pose hợp lệ**, không phải toàn bộ COCO val2017 hay test độc lập. Best checkpoint được chọn trên chính validation. Các recipe và nguồn pretrained khác nhau nên không quy toàn bộ chênh lệch cho kiến trúc.

- [Bảng GT bbox](results/v4/20261128T042800_762602Z/comparison/gt_bbox_comparison.csv): pose với khung người từ nhãn thật.
- [Bảng YOLO bbox](results/v4/20261128T042800_762602Z/comparison/yolo_bbox_comparison.csv): cả pipeline, dùng cùng detection cho các model.
- Metrics đầy đủ: AP, AP50, AP75, AP_medium, AP_large, AR, AR50, AR75, AR_medium, AR_large trong thư mục `gt_bbox/` và `yolo_bbox/` của mỗi model.
- Protocol: 17 COCO keypoints, input 256×192, heatmap 64×48, flip test, OKS NMS 0.9, COCOeval maxDets=20, đúng image IDs trong manifest.

| Model | Pose stage (ms/người) | Pipeline YOLO + pose (ms/ảnh) | Pipeline ảnh/giây |
|---|---:|---:|---:|
| SimpleBaseline | 9.60 | 17.12 | 58.42 |
| ViTPose-B | 14.08 | 21.62 | 46.25 |

Đo FP32, batch forward=1, RTX 5060 Ti 16 GB, warmup=5, repeats=20 trên **một ảnh cố định có một người**; không phải tốc độ trung bình toàn dataset. Không gồm đọc file, load model, vẽ hoặc ghi ảnh. Pose stage gồm crop/chuyển dữ liệu/decode/flip; pipeline thêm detector thật và OKS NMS. Mean/median/p95 và samples nằm trong `benchmark.json` từng model.

## Xem ảnh kết quả

Part 13 có sẵn ba ảnh so sánh từ checkpoint thật. Các cột: **ảnh gốc → nhãn COCO → SimpleBaseline → ViTPose-B**. Hàng trên dùng GT bbox, hàng dưới dùng YOLO bbox.

![So sánh pose trên ảnh COCO 785](results/v4/20261126T155428_968133Z/comparison/pose_panel_785.png)

Có thể xem trực tiếp output notebook và các PNG mà chưa tải weights/dataset. Muốn suy luận lại: chuẩn bị dữ liệu/checkpoint, bật `RUN_IMAGE_PREVIEW=True`, chỉnh `PREVIEW_IMAGE_IDS` rồi chạy Part 13 sau các cell định nghĩa. Preview chỉ xử lý các ảnh chọn, không chạy lại toàn bộ evaluation và không train.

## Cài đặt và checkpoint

Môi trường đã dùng: Python 3.12, PyTorch 2.14.0/cu132, Windows, RTX 5060 Ti. Phiên bản chính xác được giữ ở `configs/environments/requirements-local.txt`; chọn bản PyTorch tương thích CUDA/hardware của máy khi cần.

```bash
git clone https://github.com/tasdus-117/Human_Pose_Estimation.git
cd Human_Pose_Estimation
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_checkpoints.py
python -m jupyterlab
```

Hai checkpoint `best.pth` gốc nằm trong [Release v4-results](https://github.com/tasdus-117/Human_Pose_Estimation/releases/tag/v4-results), không phải Git blobs vì vượt giới hạn 100 MiB/file. Script tải về **đúng đường dẫn tương đối** trong notebook và kiểm tra SHA-256; manifest ở [checkpoints/assets.json](checkpoints/assets.json). Checkpoint chứa model, optimizer, RNG, config, history và provenance gốc. Detector YOLOv8n nhỏ được kèm trong `checkpoints/detector/`.

Backbone phục vụ lượt train mới có thể tải bằng `python scripts/download_checkpoints.py --group backbone`. Không cần backbone gốc để chạy inference từ checkpoint đã train.

## Dữ liệu và cách chạy notebook

Dataset COCO không được đẩy vào Git. Xem [data/README.md](data/README.md) để chuẩn bị annotation và ảnh đúng cấu trúc; hai manifest kèm repo xác định tập ảnh/hashes chính xác. Part 2 hiện khởi tạo chung train và validation nên cần chuẩn bị cả hai trước khi chạy từ kernel sạch. Ba ảnh ví dụ và nguồn/license có trong `examples/`.

Các cờ train, smoke, tiny-overfit, evaluation, benchmark, download và preview mặc định **tắt**. Hai model có checkpoint hợp lệ được chọn sẵn; đường dẫn inference dùng run `20261126T155428_968133Z`. Mở notebook từ repo root hoặc thư mục `notebooks/`.

1. Chuẩn bị dependencies, checkpoint và dữ liệu, rồi chạy các cell định nghĩa/kiểm tra.
2. Đánh giá lại: giữ `RUN_TRAINING=False`; bật `RUN_EVALUATION=True` trước Part 12. Kết quả mới vào một RUN_ID mới, không ghi đè kết quả đã công bố.
3. Đo tốc độ: bật `RUN_BENCHMARK=True` trước Part 12. Chỉ xem ảnh nhanh: bật `RUN_IMAGE_PREVIEW=True` trước Part 13.
4. Train mới: tải backbone, dùng RUN_ID mới, chọn model rồi chủ động bật train. Với TokenPose cần chẩn đoán/sửa trước khi chạy dài; lịch LR gốc có milestone ngoài budget 50 epoch, được notebook cảnh báo.

Training run đã lưu: `20261126T155428_968133Z`. Evaluation/benchmark run đã lưu: `20261128T042800_762602Z`. SimpleBaseline hoàn thành 50 epoch; ViTPose early stopping ở epoch 39. TokenPose bị interrupt sau khi phát hiện backbone collapse: đặc trưng gần 0 và dự đoán không thay đổi theo ảnh. Đã xác nhận khác biệt optimizer: v4 truyền weight decay 1e-4 vào Adam, trong khi mã tác giả dùng Adam không weight decay. Notebook TokenPose-B riêng sửa về 0, thêm guard backbone và schema/output riêng; chưa chạy thử model hoặc train bản sửa theo yêu cầu người dùng. Không công bố failed weights như checkpoint sử dụng được.

## TokenPose-B v2 — code tối ưu tốc độ

Có thêm [TokenPose_B_v2.ipynb](notebooks/TokenPose_B_v2.ipynb): 4 worker train / 2 worker validation, prefetch + persistent workers, microbatch 16 × accumulation 2 và SDPA. Cần giữ thư mục `pose_data/` khi chép notebook sang máy khác. [Hướng dẫn v2](docs/TOKENPOSE_V2.md) giải thích cấu hình, checkpoint riêng và cách kiểm tra. Bản này chỉ được chuẩn bị code/kiểm tra tĩnh; chưa chạy model hoặc đo mức tăng tốc.

## Chạy riêng TokenPose-B sau sửa lỗi

Mở [TokenPose_B.ipynb](notebooks/TokenPose_B.ipynb), dùng HRNet pretrained đã có và đặt `RUN_TRAINING=True` khi sẵn sàng. Lượt này khởi tạo mới, không resume checkpoint v4 đã collapse; không train hai model kia. Output ở `results/tokenpose_b_fixed/<RUN_ID>/` và `checkpoints/tokenpose_b_fixed/<RUN_ID>/`. Chi tiết: [TOKENPOSE_FIX.md](docs/TOKENPOSE_FIX.md).

## Cấu trúc repo

```text
notebooks/       Notebook v4 và output ảnh preview
checkpoints/     Manifest/link weights, detector; best.pth tải từ Releases
results/v4/      History, curves, metadata, predictions, metrics, benchmark, ảnh
cache/manifests/ Danh sách ảnh cố định và SHA-256
configs/         Môi trường và nguồn implementation/pretrain
data/            Hướng dẫn chuẩn bị COCO; dataset không nằm trong Git
examples/        Ba ảnh mẫu, annotation và metadata nguồn/license
scripts/         Tải/kiểm tra checkpoint
tests/           Kiểm tra v4 và downloader
docs/            Danh sách file được chọn khi công bố
```

[Phân công công việc](PHAN_CONG_HUMAN_POSE_ESTIMATION.md) · [Phạm vi đóng gói](docs/PACKAGING.md) · [Nguồn và giấy phép bên thứ ba](THIRD_PARTY.md).

## Kiểm tra

```bash
python -m unittest discover -s tests -v
```

Tests dùng fixture; không thay thế kết quả evaluation thật trong `results/`. Mã mô hình nằm trực tiếp trong notebook, không cần clone `third_party/` để import constructor.
