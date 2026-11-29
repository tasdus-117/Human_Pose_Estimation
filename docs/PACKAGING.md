# Publication contents

Included: standalone v4 notebook; exact dataset manifests; pinned environment/source references; v4 tests; latest complete two-model evaluation predictions, metrics, benchmark and diagnostics; training history/curves/metadata; selected image previews/examples; work assignments; checkpoint download manifest.

Release assets: original best.pth for SimpleBaseline and ViTPose with SHA-256. These contain full v4 state. Small shared YOLO detector is in the Git repository.

Excluded: .venv, raw COCO/full dataset, v1–v3 notebooks/checkpoints, duplicate last.pth states, failed TokenPose weights, partial downloads, synthetic verification checkpoints and cloned third_party histories. v4 defines models in the notebook and does not import third_party constructors. TokenPose logs remain as failed-run evidence.

The published notebook copy uses a portable root, two valid models by default, explicit inference paths and expensive execution flags off. Preview output is retained at publication resolution. Model/training algorithms and recorded experiment metrics are unchanged. The original working folder is untouched.

Training run: 20261126T155428_968133Z. Evaluation/benchmark run: 20261128T042800_762602Z. No independent held-out test was performed.

Added standalone TokenPose_B.ipynb with corrected effective Adam recipe and backbone guards. Prepared as code only: no model execution/training was performed for this correction. It writes to separate tokenpose_b_fixed directories and rejects old v4 checkpoint schemas.

## Completed TokenPose v2 publication — 29 November 2026

Included the completed 20261128T061240_842601Z run: 50-epoch history, summary, learning curves, all GT/YOLO predictions and metrics, benchmark, image panels, detector cache and preview records. User-run verification JSON reports are included; synthetic checkpoint binaries remain excluded. Best epoch 49 and last epoch 50 original checkpoint files are distributed as release assets. The examples directory contains the original three preview inputs. Updated the v2 notebook with saved inference paths and an artifact-based final summary, preserving model definitions. The shared v4 and v2 detector caches are stored with original bytes to retain their provenance hash. See tokenpose_v2_publication.json for the file inventory.
