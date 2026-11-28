# Checkpoints

Trained SimpleBaseline and ViTPose best checkpoints are attached to the [v4-results release](https://github.com/tasdus-117/Human_Pose_Estimation/releases/tag/v4-results). They exceed GitHub's regular Git file limit.

Run `python scripts/download_checkpoints.py` from the repository root to restore the exact paths used by notebook v4. SHA-256 checksums and original byte sizes are recorded in [assets.json](assets.json). These are full original v4 checkpoints, including optimizer/RNG/config/history, not converted model-zoo weights.

For a new training run, `python scripts/download_checkpoints.py --group backbone` fetches the three original pretrained backbones from upstream. TokenPose trained weights are excluded because its run failed. The original YOLOv8n detector is included in `detector/yolov8n.pt`.

Checkpoint files contain historical initialization provenance paths from the original machine. Runtime paths are configured relative to this repository. Only load checkpoints from trusted sources.
