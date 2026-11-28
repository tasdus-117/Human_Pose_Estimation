# Standalone TokenPose-B correction

Notebook: [TokenPose_B.ipynb](../notebooks/TokenPose_B.ipynb). It defines its own model/data/train/evaluation code; it does not import or execute v4 or train SimpleBaseline/ViTPose.

## Evidence and correction

The failed v4 backbone weights/features approached zero and different images produced identical heatmaps. v4 passed `weight_decay=1e-4` into Adam. The pinned author implementation actually constructs `Adam(model.parameters(), lr=cfg.TRAIN.LR)` with the default zero decay; its YAML WD value is only consumed by the SGD branch. This is a confirmed recipe mismatch consistent with the observed shrinkage, not proof that validation accuracy has recovered.

Source: https://github.com/leeyegy/TokenPose/blob/ac939fa02289bfb23b73321213fd49d1cd292476/lib/utils/utils.py#L65

The standalone optimizer explicitly uses decay 0 and rejects a nonzero configuration. Architecture, pretrained mapping, loss and coordinate conventions are retained. The local budget stays 50 epochs, with LR drops at 35/45; this is a shortened local schedule, not the official 300-epoch schedule (200/260).

## Running

1. Open from the existing project root or notebooks/. Reuse data/, fixed manifests, and checkpoints/backbones/tokenpose_b/hrnet_w32-36af842e.pth.
2. Start from HRNet ImageNet initialization. The failed v4 checkpoint is not a useful resume state and is rejected by the new schema.
3. Set RUN_TRAINING=True only when ready; all execution switches are off by default. Optional smoke/tiny-overfit are separate opt-ins.
4. A backbone health check on distinct fixed validation crops runs before full training and after each epoch, before the epoch checkpoint is saved. It checks finite features, nonzero feature/weight magnitude and input dependence; no validation gradients are taken.
5. Artifacts are isolated under results/tokenpose_b_fixed/<RUN_ID>/ and checkpoints/tokenpose_b_fixed/<RUN_ID>/. For resume retain RUN_ID/config and set RESUME_PATHS to that corrected run's last.pth. Inference defaults to its best.pth.

Only code, syntax and notebook structure were checked for this handoff. No model forward, smoke, optimizer experiment, training or full evaluation of the correction was run, as requested. No accuracy improvement is claimed.
