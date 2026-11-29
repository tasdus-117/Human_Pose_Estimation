# Checkpoints

Original full checkpoints are distributed through GitHub Releases. Exact destination paths, byte sizes and SHA-256 are in [assets.json](assets.json).

| Model/state | Release | Epoch |
|---|---|---:|
| SimpleBaseline best | [v4-results](https://github.com/tasdus-117/Human_Pose_Estimation/releases/tag/v4-results) | 47 |
| ViTPose-B best | [v4-results](https://github.com/tasdus-117/Human_Pose_Estimation/releases/tag/v4-results) | 31 |
| TokenPose-B v2 best | [tokenpose-v2-results](https://github.com/tasdus-117/Human_Pose_Estimation/releases/tag/tokenpose-v2-results) | 49 |
| TokenPose-B v2 last/resume | [tokenpose-v2-results](https://github.com/tasdus-117/Human_Pose_Estimation/releases/tag/tokenpose-v2-results) | 50 |

```bash
# Best checkpoints for all three models
python scripts/download_checkpoints.py
# TokenPose v2 best only
python scripts/download_checkpoints.py --model tokenpose_b
# TokenPose v2 last for resume
python scripts/download_checkpoints.py --group resume --model tokenpose_b
# HRNet initialization for new training
python scripts/download_checkpoints.py --group backbone --model tokenpose_b
```

Files retain model, optimizer, scheduler, scaler, RNG, config and history. TokenPose v2 uses schema tokenpose_b_fast_v2 and restores to checkpoints/tokenpose_b_fast_v2/20261128T061240_842601Z/tokenpose_b/.

Failed old TokenPose weights and synthetic roundtrip fixtures are excluded. Upstream backbone URLs/hashes remain in the manifest; the shared YOLOv8n detector is included in detector/yolov8n.pt. Checkpoint provenance retains historical machine paths; runtime paths are repository-relative. Downloads preserve original checkpoint bytes.
