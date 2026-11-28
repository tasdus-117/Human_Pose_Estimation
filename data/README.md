# COCO data — prepare separately

The full dataset is not committed. Notebook Part 2 requires:

```text
data/annotations/person_keypoints_train2017.json
data/annotations/person_keypoints_val2017.json
data/train2017/<12-digit-image-id>.jpg
data/val2017/<12-digit-image-id>.jpg
```

Download COCO 2017 train/val images and train/val annotations from https://cocodataset.org/#download and extract to these paths. A full download is a superset of the fixed manifests: the experiment still uses only recorded image IDs.

cache/manifests/*_available_v2.json contains selected filenames, image SHA-256 and annotation SHA-256. Keep the official annotation files unchanged. The current shared initialization needs both train and val data even for evaluation-only execution.

Subset: 56,599 training images / 149,813 usable training poses; 2,346 validation images / 6,352 usable validation poses. All selected val images contain labeled people; this is not all COCO or a representative sample of images without people.

Three sample images and original annotation/source/license metadata are in examples/. They do not replace the full fixed dataset. COCO terms: https://cocodataset.org/#termsofuse .
