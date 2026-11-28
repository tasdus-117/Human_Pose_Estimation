# Sources and attribution

Pinned commits/configurations are in configs/v4/sources.json.

- SimpleBaseline: https://github.com/microsoft/human-pose-estimation.pytorch (MIT).
- ViTPose: https://github.com/ViTAE-Transformer/ViTPose (upstream license).
- TokenPose: https://github.com/leeyegy/TokenPose (upstream license).
- ResNet-50 ImageNet weights: PyTorch/Torchvision.
- MAE ViT-B: https://github.com/facebookresearch/mae .
- HRNet-W32: https://github.com/HRNet/HRNet-Image-Classification .
- YOLOv8n detector / Ultralytics: https://github.com/ultralytics/ultralytics (AGPL-3.0 or upstream commercial terms). The included detector is not authored by this project; upstream license is preserved under licenses/.
- COCO annotations/photos: https://cocodataset.org/#termsofuse . Sample-photo source and license metadata are in examples/annotations.json.

Third-party repositories are referenced rather than vendored. Original trained checkpoints retain initialization provenance. No blanket license is asserted over upstream code, pretrained weights or COCO photos.
