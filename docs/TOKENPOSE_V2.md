# TokenPose-B v2 performance code

Open [TokenPose_B_v2.ipynb](../notebooks/TokenPose_B_v2.ipynb). Keep [pose_data/tokenpose_v2.py](../pose_data/tokenpose_v2.py) and its package directory alongside the notebook project. Workers must import that module on Windows; they do not import the notebook or its kernel globals.

## Defaults

| Setting | V1 | V2 |
|---|---:|---:|
| Train workers | 0 | 4 |
| Validation workers | 0 | 2 |
| Microbatch | 8 | 16 |
| Gradient accumulation | 4 | 2 |
| Effective batch | 32 | 32 |
| Attention | explicit matmul/softmax | PyTorch SDPA, backend chosen automatically |
| Loader prefetch | synchronous | 2 batches per worker |
| Persistent workers | no | yes |

AMP, pinned host memory, nonblocking transfers, the zero-decay Adam correction, backbone guards, fixed data manifests and full validation protocol remain enabled as configured. The local recipe stays 50 epochs with LR drops at 35/45. Model parameter names/shapes are unchanged by SDPA.

SDPA has the same scale and zero attention dropout as the reference implementation. A supported fused backend is selected by PyTorch when available, with math fallback otherwise. Fused kernels and a larger microbatch can change floating-point results; BatchNorm sees 16 samples instead of 8. This is a new training configuration, not a guarantee of identical trajectories or scores.

## Workers and checkpointing

Only the required annotation fields and image metadata are sent to workers; keypoints are stored as the same float32 values used by preprocessing. Worker CPU thread counts are limited to avoid nested thread pools.

Augmentation is derived from seed, epoch and sample index. EpochShuffleSampler sends `(epoch,index)` to the dataset, including through persistent workers. The training function sets its epoch before iteration. This avoids relying on mutable worker RNG state or a parent-side epoch variable that persistent workers cannot see. Every training sample appears once per epoch, with ordered batch delivery.

V2 writes to results/tokenpose_b_fast_v2/ and checkpoints/tokenpose_b_fast_v2/, uses schema tokenpose_b_fast_v2, and records loader/SDPA settings plus a normalized module hash in checkpoint identity. Resume only a v2 last.pth at an epoch boundary, keeping RUN_ID and configuration unchanged. Old v1/v4 states are rejected rather than silently treated as a v2 resume. The default is a fresh run.

## Using it

1. Open from the project root or notebooks/; reuse the existing data/, manifests, HRNet pretrained backbone and detector.
2. All execution flags are off. Set RUN_TRAINING=True only when ready. Use one full training job on the GPU at a time.
3. For a smaller microbatch, select batch_size=8 and accumulation=4 before starting a new run. For loader diagnosis, select NUM_WORKERS=0 and VAL_NUM_WORKERS=0; prefetch/persistent options are then omitted correctly.
4. USE_SDPA=False selects reference attention for a new-run comparison. Compare recorded epoch seconds and persons/s on the same data and hardware to measure actual improvement.

Static syntax/structure checks only were performed for this handoff. No model, smoke, training or performance test was run at the user's request; no speedup is claimed. Optional CPU regression checks are provided in tests/test_tokenpose_v2.py. Run `python -m unittest discover -s tests -p test_tokenpose_v2.py -v` when you choose; it checks attention outputs/gradients, sampler coverage and dataset pickling/deterministic augmentation, not real Windows worker execution or full training throughput.

Sources: [PyTorch DataLoader and Windows spawn](https://docs.pytorch.org/docs/2.14/data.html#platform-specific-behaviors), [SDPA](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_dot_product_attention.html).

## Completed run

The initial code handoff above was static-only. The user subsequently completed 50 epochs and full evaluation/benchmark for run 20261128T061240_842601Z. Best epoch 49 achieves 67.30 GT-bbox AP and 61.66 YOLO-bbox AP. See [completed results](TOKENPOSE_V2_RESULTS.md). Best and last checkpoints are available in the tokenpose-v2-results GitHub Release. Publication only inspected saved artifacts; it did not rerun training or model inference.
