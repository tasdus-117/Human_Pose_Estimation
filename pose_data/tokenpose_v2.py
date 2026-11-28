"""CPU-only, importable data pipeline for TokenPose_B_v2.ipynb on Windows spawn.

Workers import this module, not a notebook/kernel. Augmentation is a pure function
of (seed, epoch, sample index), including when persistent workers are reused.
Source: https://docs.pytorch.org/docs/2.14/data.html#platform-specific-behaviors
"""
from pathlib import Path
from functools import lru_cache
import random
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, Sampler

INPUT_HW, HEATMAP_HW = (256,192), (64,48)
FLIP_INDEX = [0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15]

def flip_joints(joints, width):
    result = joints.copy()
    result[:, 0] = width - 1 - result[:, 0]
    return result[FLIP_INDEX]

def center_scale(box):
    x, y, w, h = box
    center = np.array([x + w / 2, y + h / 2], np.float32)
    w = max(w, h * 192 / 256)
    h = w * 256 / 192
    return (center, np.array([w, h], np.float32) * 1.25)

def affine(name, center, size, rotation=0, out_wh=(192, 256)):
    theta = np.deg2rad(rotation)
    sn, cs = (np.sin(theta), np.cos(theta))
    if name == 'vitpose_b':
        sx, sy = (np.asarray(out_wh) - 1) / size
        return np.array([[cs * sx, -sn * sx, sx * (-center[0] * cs + center[1] * sn + size[0] / 2)], [sn * sy, cs * sy, sy * (-center[0] * sn - center[1] * cs + size[1] / 2)]], np.float32)
    endpoint = 1 if name == 'tokenpose_b' else 0
    src_dir = np.array([sn, -cs], np.float32) * (size[0] - endpoint) / 2
    dst_center = (np.array(out_wh, np.float32) - endpoint) / 2
    dst_dir = np.array([0, -(out_wh[0] - endpoint) / 2], np.float32)

    def triple(c, d):
        second = c + d
        v = c - second
        return np.float32([c, second, second + np.array([-v[1], v[0]])])
    return cv2.getAffineTransform(triple(center, src_dir), triple(dst_center, dst_dir))

def transform_xy(xy, matrix):
    return np.c_[xy, np.ones(len(xy))] @ matrix.T

def heatmap_targets(name, joints, sigma=2):
    h, w = HEATMAP_HW
    target = np.zeros((17, h, w), np.float32)
    weights = (joints[:, 2] > 0).astype(np.float32)
    stride = (np.array(INPUT_HW[::-1]) - 1) / (np.array([w, h]) - 1) if name == 'vitpose_b' else np.array([4.0, 4.0])
    radius = 3 * sigma
    for k in range(17):
        if not weights[k]:
            continue
        mu = joints[k, :2] / stride
        anchor = np.floor(mu + 0.5).astype(int)
        left, top = anchor - radius
        right, bottom = anchor + radius + 1
        if left >= w or top >= h or right <= 0 or (bottom <= 0):
            weights[k] = 0
            continue
        xs = np.arange(max(0, left), min(w, right))
        ys = np.arange(max(0, top), min(h, bottom))
        center = mu if name == 'vitpose_b' else anchor
        target[k, ys[:, None], xs[None, :]] = np.exp(-((xs[None, :] - center[0]) ** 2 + (ys[:, None] - center[1]) ** 2) / (2 * sigma ** 2))
    return (torch.from_numpy(target), torch.from_numpy(weights[:, None]))

@lru_cache(maxsize=16)
def decoded_rgb(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise OSError(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb.setflags(write=False)
    return rgb

def normalize(rgb):
    array = (rgb.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return torch.from_numpy(array.transpose(2, 0, 1).copy())

class SpawnPoseDataset(Dataset):
    def __init__(self, data_root, split, instances, images, config, allowed_ids, augment=False, seed=117):
        if augment and split!='train2017':
            raise ValueError('Validation augmentation is disabled')
        allowed=set(allowed_ids)
        if any(a['image_id'] not in allowed for a in instances):
            raise ValueError('Dataset instances must belong to the fixed manifest')
        self.name, self.data_root, self.split = 'tokenpose_b', Path(data_root), split
        self.config, self.augment, self.seed = dict(config), bool(augment), int(seed)
        # Float32 keypoints match the original conversion and reduce per-worker RAM.
        self.instances=[dict(id=a['id'],image_id=a['image_id'],bbox=list(a['bbox']),
            keypoints=np.asarray(a['keypoints'],dtype=np.float32)) for a in instances]
        used={a['image_id'] for a in self.instances}
        self.images={i:{k:images[i][k] for k in ['file_name','width','height']} for i in used}

    def __len__(self):
        return len(self.instances)

    def __getitem__(self, index):
        if isinstance(index, tuple):
            epoch, index = index
        else:
            epoch = 0
        a = self.instances[int(index)]
        info = self.images[a['image_id']]
        rgb = decoded_rgb(str(self.data_root / self.split / info['file_name']))
        joints = np.float32(a['keypoints']).reshape(17, 3).copy()
        center, size = center_scale(a['bbox'])
        rotation = 0.0
        cfg = self.config
        if self.augment:
            sample_seed = (self.seed + int(epoch) * len(self.instances) + int(index)) % (2**32)
            py_rng = random.Random(sample_seed)
            np_rng = np.random.RandomState(sample_seed)
            if py_rng.random() < 0.5:
                rgb = rgb[:, ::-1].copy()
                joints = flip_joints(joints, info['width'])
                center[0] = info['width'] - 1 - center[0]
            if (joints[:, 2] > 0).sum() > 8 and py_rng.random() < 0.3:
                upper = np.arange(11)
                lower = np.arange(11, 17)
                group = upper if np_rng.randn() < 0.5 else lower
                chosen = joints[group][joints[group, 2] > 0, :2]
                if len(chosen) < 3:
                    chosen = joints[upper][joints[upper, 2] > 0, :2]
                if len(chosen) >= 3:
                    center = chosen.mean(0)
                    span = chosen.max(0) - chosen.min(0)
                    size = np.array([max(span[0], span[1] * 192 / 256), max(span[1], span[0] * 256 / 192)], np.float32) * 1.5
                    size = np.maximum(size, 2.0)
            sf = cfg['scale_factor']
            size *= np.clip(np_rng.randn() * sf + 1, 1 - sf, 1 + sf)
            if py_rng.random() <= 0.6:
                rotation = float(np.clip(np_rng.randn() * cfg['rotation'], -2 * cfg['rotation'], 2 * cfg['rotation']))
        matrix = affine(self.name, center, size, rotation)
        crop = cv2.warpAffine(rgb, matrix, INPUT_HW[::-1], flags=cv2.INTER_LINEAR)
        joints[:, :2] = transform_xy(joints[:, :2], matrix)
        target, weight = heatmap_targets(self.name, joints, cfg['sigma'])
        return dict(image=normalize(crop), target=target, weight=weight, center=center.astype(np.float32), size=size.astype(np.float32), image_id=a['image_id'], annotation_id=a['id'])

class EpochShuffleSampler(Sampler):
    """Send (epoch,index) to workers so reused workers receive the current epoch."""
    def __init__(self, dataset, seed=117):
        self.dataset, self.seed, self.epoch = dataset, int(seed), 0

    def set_epoch(self, epoch):
        self.epoch=int(epoch)

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        generator=torch.Generator().manual_seed(self.seed+self.epoch)
        for index in torch.randperm(len(self.dataset),generator=generator).tolist():
            yield self.epoch,index


def worker_init_fn(worker_id):
    # Avoid each of the loader processes spawning another pool of CPU threads.
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    worker_seed=torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
