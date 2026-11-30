# Human Pose Estimation

So sánh **SimpleBaseline ResNet-50 (CNN), ViTPose-B (Transformer) và TokenPose-B (hybrid)** trên subset COCO 2017 cố định. Mã so sánh và kết quả đã công bố nằm trong [notebook v4](notebooks/Human_Pose_Estimation_Comparison_v4.ipynb). Có thêm [notebook TokenPose-B riêng](notebooks/TokenPose_B.ipynb) để khởi chạy lại sau sửa lỗi optimizer.

**Cả ba model đã có kết quả:** SimpleBaseline, ViTPose-B và TokenPose-B v2. TokenPose v2 hoàn thành 50 epoch; lượt TokenPose v4 bị collapse trước đó chỉ được giữ làm lịch sử chẩn đoán.

## Kết quả thực nghiệm

| Model | Best epoch | AP — GT bbox | AP — YOLO bbox |
|---|---:|---:|---:|
| SimpleBaseline ResNet-50 | 47 | 68.54 | 62.87 |
| ViTPose-B | 31 | 71.19 | 65.21 |
| TokenPose-B v2 | 49 | 67.30 | 61.66 |

AP trong bảng dùng thang 0–100; JSON lưu thang 0–1. Đây là **validation trên 2.346 ảnh / 6.352 pose hợp lệ**, không phải toàn bộ COCO val2017 hay test độc lập. Best checkpoint được chọn trên chính validation. Các recipe và nguồn pretrained khác nhau nên không quy toàn bộ chênh lệch cho kiến trúc.

- [Bảng tổng hợp cả ba model](results/comparison_all_models.csv), kèm [JSON và provenance](results/comparison_all_models.json).
- [Bảng GT bbox của hai model v4](results/v4/20261128T042800_762602Z/comparison/gt_bbox_comparison.csv): pose với khung người từ nhãn thật.
- [Bảng YOLO bbox](results/v4/20261128T042800_762602Z/comparison/yolo_bbox_comparison.csv): cả pipeline, dùng cùng detection cho các model.
- Metrics đầy đủ: AP, AP50, AP75, AP_medium, AP_large, AR, AR50, AR75, AR_medium, AR_large trong thư mục `gt_bbox/` và `yolo_bbox/` của mỗi model.
- Protocol: 17 COCO keypoints, input 256×192, heatmap 64×48, flip test, OKS NMS 0.9, COCOeval maxDets=20, đúng image IDs trong manifest.

| Model | Pose stage (ms/người) | Pipeline YOLO + pose (ms/ảnh) | Pipeline ảnh/giây |
|---|---:|---:|---:|
| SimpleBaseline | 9.60 | 17.12 | 58.42 |
| ViTPose-B | 14.08 | 21.62 | 46.25 |
| TokenPose-B v2 | 35.75 | 41.11 | 24.33 |

Đo FP32, batch forward=1, RTX 5060 Ti 16 GB, warmup=5, repeats=20 trên **một ảnh cố định có một người**; không phải tốc độ trung bình toàn dataset. Không gồm đọc file, load model, vẽ hoặc ghi ảnh. Pose stage gồm crop/chuyển dữ liệu/decode/flip; pipeline thêm detector thật và OKS NMS. Mean/median/p95 và samples nằm trong `benchmark.json` từng model.

## Xem ảnh kết quả

Part 13 có sẵn ba ảnh so sánh từ checkpoint thật. Các cột: **ảnh gốc → nhãn COCO → SimpleBaseline → ViTPose-B**. Hàng trên dùng GT bbox, hàng dưới dùng YOLO bbox. Khung màu cyan trên cột model là bbox đầu vào dùng để crop người; cột nhãn COCO luôn hiển thị GT bbox.

[![SimpleBaseline và ViTPose-B: khung GT/YOLO màu cyan trên ảnh COCO 785](results/v4/20261128T042800_762602Z/comparison/pose_panel_785.png?v=bbox)](results/v4/20261128T042800_762602Z/comparison/pose_panel_785.png)

Có thể xem trực tiếp output notebook và các PNG mà chưa tải weights/dataset. Muốn suy luận lại: chuẩn bị dữ liệu/checkpoint, bật `RUN_IMAGE_PREVIEW=True`, chỉnh `PREVIEW_IMAGE_IDS` rồi chạy Part 13 sau các cell định nghĩa. Preview chỉ xử lý các ảnh chọn, không chạy lại toàn bộ evaluation và không train.

TokenPose v2 có bộ ảnh riêng gồm **ảnh gốc → nhãn COCO → TokenPose-B v2** trong [kết quả hoàn tất](docs/TOKENPOSE_V2_RESULTS.md). Hàng trên dùng GT bbox, hàng dưới dùng YOLO bbox; khung màu cyan là bbox đầu vào. Các ảnh gốc dùng để kiểm tra nằm trong [examples/images/](examples/images), kèm annotation và metadata nguồn/license.

[![TokenPose-B v2: khung GT/YOLO màu cyan trên ảnh COCO 785](results/tokenpose_b_fast_v2/20261128T061240_842601Z/comparison/pose_panel_785.png?v=bbox)](results/tokenpose_b_fast_v2/20261128T061240_842601Z/comparison/pose_panel_785.png)

Bấm vào ảnh để xem kích thước đầy đủ và nhìn rõ bbox/keypoint.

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

Checkpoint lớn nằm trong [Release v4-results](https://github.com/tasdus-117/Human_Pose_Estimation/releases/tag/v4-results) cho SimpleBaseline/ViTPose và [Release tokenpose-v2-results](https://github.com/tasdus-117/Human_Pose_Estimation/releases/tag/tokenpose-v2-results) cho TokenPose v2. TokenPose có cả best.pth epoch 49 và last.pth epoch 50 để resume. [Manifest](checkpoints/assets.json) ghi đúng đường dẫn, byte size và SHA-256. Tải riêng TokenPose best bằng `python scripts/download_checkpoints.py --model tokenpose_b`; tải last bằng `python scripts/download_checkpoints.py --group resume --model tokenpose_b`. Detector nhỏ vẫn nằm trong checkpoints/detector/.

Backbone phục vụ lượt train mới có thể tải bằng `python scripts/download_checkpoints.py --group backbone`. Không cần backbone gốc để chạy inference từ checkpoint đã train.

## Dữ liệu và cách chạy notebook

Dataset COCO không được đẩy vào Git. Xem [data/README.md](data/README.md) để chuẩn bị annotation và ảnh đúng cấu trúc; hai manifest kèm repo xác định tập ảnh/hashes chính xác. Part 2 hiện khởi tạo chung train và validation nên cần chuẩn bị cả hai trước khi chạy từ kernel sạch. Ba ảnh ví dụ và nguồn/license có trong `examples/`.

Các cờ train, smoke, tiny-overfit, evaluation, benchmark, download và preview mặc định **tắt**. Notebook v4 chọn sẵn SimpleBaseline và ViTPose; TokenPose v2 chạy riêng, đường dẫn inference dùng run `20261126T155428_968133Z`. Mở notebook từ repo root hoặc thư mục `notebooks/`.

1. Chuẩn bị dependencies, checkpoint và dữ liệu, rồi chạy các cell định nghĩa/kiểm tra.
2. Đánh giá lại: giữ `RUN_TRAINING=False`; bật `RUN_EVALUATION=True` trước Part 12. Kết quả mới vào một RUN_ID mới, không ghi đè kết quả đã công bố.
3. Đo tốc độ: bật `RUN_BENCHMARK=True` trước Part 12. Chỉ xem ảnh nhanh: bật `RUN_IMAGE_PREVIEW=True` trước Part 13.
4. Train mới: tải backbone, dùng RUN_ID mới, chọn model rồi chủ động bật train. TokenPose dùng notebook v2 đã sửa optimizer và lịch LR 35/45; cell TokenPose trong v4 là phiên bản cũ. Lượt SimpleBaseline/ViTPose giữ cấu hình thí nghiệm đã công bố.

Hai model đầu: training run `20261126T155428_968133Z`, evaluation/benchmark run `20261128T042800_762602Z`. SimpleBaseline hoàn thành 50 epoch; ViTPose early stopping ở epoch 39. TokenPose v2: run `20261128T061240_842601Z`, hoàn thành 50 epoch, best epoch 49; training, full evaluation, benchmark và preview đều có artifact đã lưu. Lượt v4 TokenPose trước đó bị collapse; bản v2 dùng Adam weight decay 0 theo code tác giả và ghi nhận backbone health theo epoch. Các kết quả mới do người dùng chạy; lần công bố này đọc và đóng gói artifact, không chạy lại model.

## TokenPose-B v2 — code tối ưu tốc độ

Có thêm [TokenPose_B_v2.ipynb](notebooks/TokenPose_B_v2.ipynb): 4 worker train / 2 worker validation, prefetch + persistent workers, microbatch 16 × accumulation 2 và SDPA. Cần giữ thư mục `pose_data/` khi chép notebook sang máy khác. [Hướng dẫn v2](docs/TOKENPOSE_V2.md) giải thích cấu hình, checkpoint riêng và cách kiểm tra. Người dùng đã hoàn tất lượt v2; [kết quả và checkpoint](docs/TOKENPOSE_V2_RESULTS.md) đã được công bố. Notebook kèm tóm tắt artifact cuối và đường dẫn inference tới best epoch 49.

## Chạy riêng TokenPose-B sau sửa lỗi

Mở [TokenPose_B.ipynb](notebooks/TokenPose_B.ipynb), dùng HRNet pretrained đã có và đặt `RUN_TRAINING=True` khi sẵn sàng. Lượt này khởi tạo mới, không resume checkpoint v4 đã collapse; không train hai model kia. Output ở `results/tokenpose_b_fixed/<RUN_ID>/` và `checkpoints/tokenpose_b_fixed/<RUN_ID>/`. Chi tiết: [TOKENPOSE_FIX.md](docs/TOKENPOSE_FIX.md).

## Cấu trúc repo

```text
notebooks/       Notebook v4 và output ảnh preview
checkpoints/     Manifest/link weights, detector; best.pth tải từ Releases
results/         Kết quả v4, TokenPose v2 và bảng so sánh đủ ba model
cache/manifests/ Danh sách ảnh cố định và SHA-256
configs/         Môi trường và nguồn implementation/pretrain
pose_data/       Module dữ liệu import được cho worker Windows của TokenPose v2
data/            Hướng dẫn chuẩn bị COCO; dataset không nằm trong Git
examples/        Ba ảnh mẫu, annotation và metadata nguồn/license
scripts/         Tải/kiểm tra checkpoint
tests/           Kiểm tra v4, pipeline/attention v2 và downloader
docs/            Danh sách file được chọn khi công bố
```

[Phân công công việc](PHAN_CONG_HUMAN_POSE_ESTIMATION.md) · [Phạm vi đóng gói](docs/PACKAGING.md) · [Nguồn và giấy phép bên thứ ba](THIRD_PARTY.md).

## Kiểm tra

```bash
python -m unittest discover -s tests -v
```

Tests dùng fixture; không thay thế kết quả evaluation thật trong `results/`. Mã mô hình nằm trực tiếp trong notebook, không cần clone `third_party/` để import constructor.
