# Phân công công việc — Human Pose Estimation v4

Nguồn chưa cung cấp tên thành viên; giữ ký hiệu TV1–TV3, không gán tên giả.

| Thành viên | Phần phụ trách | Sản phẩm bàn giao |
|---|---|---|
| Nguyễn Chí Hoàng Tú | Part 4: SimpleBaseline ResNet-50, CNN | Backbone ImageNet; decoder deconv; training, checkpoint, hai chế độ evaluation |
| Nguyễn Quang Minh | Part 5: ViTPose-B, Transformer | Backbone MAE; pose head; mapping/position embedding; training, checkpoint, evaluation |
| Trần Xuân Việt | Part 6: TokenPose-B, hybrid | HRNet-W32 đến stage3 + transformer/keypoint tokens; chẩn đoán lượt train thất bại |
| Cả nhóm | Part 0–3, 7–13 | Manifest/dataset, loss/decoder, audit, training loop, GT/YOLO evaluation, benchmark, hình và báo cáo |

Mỗi thành viên ghi nguồn/commit/hash, augmentation, optimizer, learning rate/scheduler, effective batch, AMP, budget và số epoch thật. Khởi tạo bằng backbone ImageNet/MAE; phân biệt với pose checkpoint đã train.

Bàn giao history, learning curves, metadata, checkpoint tốt nhất, predictions/metrics GT và YOLO, benchmark và hình trên cùng image IDs. Weights lớn nằm trong GitHub Releases; checkpoints/assets.json ghi đường dẫn và SHA-256 để khôi phục.

Hiện tại: SimpleBaseline hoàn thành 50 epoch, best epoch 47; ViTPose early stopping ở epoch 39, best epoch 31. TokenPose bị interrupt sau khi phát hiện backbone collapse; không đưa failed run vào bảng xếp hạng hợp lệ.

Best được chọn bằng validation AP, không phải test độc lập. Dữ liệu chỉ là subset COCO; pretrain/recipe giữa các mô hình khác nhau, không quy toàn bộ chênh lệch cho kiến trúc.
