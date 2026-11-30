# TokenPose-B v2 — completed experiment

Run ID: `20261128T061240_842601Z`. Training finished at 50/50 epochs on 29 November 2026 (Vietnam time); best checkpoint is epoch 49. The original v4 TokenPose collapse run is separate historical evidence, not this completed run.

| Mode | AP | AP50 | AP75 | AR |
|---|---:|---:|---:|---:|
| GT bbox | 67.30 | 90.44 | 76.77 | 70.83 |
| YOLO bbox | 61.66 | 82.00 | 70.54 | 65.80 |

Scores use the 0–100 display scale; raw metrics JSON uses 0–1. Evaluation covers the fixed 2,346-image validation subset. Checkpoint selection and evaluation use validation; no independent test was performed.

- [Training history](../results/tokenpose_b_fast_v2/20261128T061240_842601Z/tokenpose_b/history.json)
- [Training summary](../results/tokenpose_b_fast_v2/20261128T061240_842601Z/tokenpose_b/training_summary.json)
- [GT metrics](../results/tokenpose_b_fast_v2/20261128T061240_842601Z/tokenpose_b/gt_bbox/metrics.json)
- [YOLO metrics](../results/tokenpose_b_fast_v2/20261128T061240_842601Z/tokenpose_b/yolo_bbox/metrics.json)
- [Benchmark](../results/tokenpose_b_fast_v2/20261128T061240_842601Z/tokenpose_b/benchmark.json)
- [All three models](../results/comparison_all_models.csv)
- [Publication inventory and provenance](tokenpose_v2_publication.json)

![Learning curves](../results/tokenpose_b_fast_v2/20261128T061240_842601Z/tokenpose_b/learning_curves.png)

Columns: original image → COCO ground truth → TokenPose-B v2. The top row uses GT boxes; the bottom row uses YOLO boxes. Cyan rectangles show input boxes; the ground-truth column always shows GT boxes. Click the image to view it at full size.

[![TokenPose-B v2 with cyan GT/YOLO input boxes](../results/tokenpose_b_fast_v2/20261128T061240_842601Z/comparison/pose_panel_785.png?v=bbox)](../results/tokenpose_b_fast_v2/20261128T061240_842601Z/comparison/pose_panel_785.png)

Three example inputs are in [examples/images/](../examples/images), with original COCO annotations and photo source/license metadata in [examples/annotations.json](../examples/annotations.json). Preview image IDs are 139, 785 and 872; all three panels and their predictions are included in the run's comparison directory. No separate test_img directory was present in the source project.

The shared YOLO cache SHA-256 is `c32ec7ca9c91ffea5b4ff1f0718a9dd9a8507d9de98cabe9a1db516d6c62455e`, matching the two-model v4 evaluation cache byte-for-byte. These cache files are exempt from Git line-ending normalization so the recorded hash remains verifiable after cloning.

Best and last checkpoints are attached to [tokenpose-v2-results](https://github.com/tasdus-117/Human_Pose_Estimation/releases/tag/tokenpose-v2-results), with sizes/SHA-256 in checkpoints/assets.json. The data module's normalized SHA-256 matches the runtime identity in the metadata and checkpoint.

The published notebook has automatic execution flags disabled, a saved inference checkpoint configured and a completed-results summary appended. Transient notebook outputs were replaced by links to saved artifacts. Model definitions are unchanged. User-run smoke/tiny-overfit/architecture JSON reports are included under the original _verification run directory; synthetic roundtrip .pth files are excluded.

Publication inspected existing artifacts only: no model forward, training, full evaluation or benchmark was rerun. Optional unit tests remain included; this publication does not claim a fresh test-suite run.
