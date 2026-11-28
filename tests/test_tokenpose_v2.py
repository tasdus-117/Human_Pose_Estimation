"""Optional CPU checks for the v2 handoff; no full TokenPose training."""
import ast
import json
import math
import pickle
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pose_data.tokenpose_v2 import EpochShuffleSampler, SpawnPoseDataset

ROOT = Path(__file__).resolve().parents[1]


class TokenPoseV2Checks(unittest.TestCase):
    def test_attention_output_and_gradients_match_reference_math(self):
        notebook = json.loads((ROOT/'notebooks/TokenPose_B_v2.ipynb').read_text(encoding='utf-8'))
        namespace = dict(torch=torch, nn=nn, F=F, math=math, USE_SDPA=True)
        tree = ast.parse(''.join(notebook['cells'][4]['source']))
        tree.body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
        exec(compile(tree, '<v2 attention definitions>', 'exec'), namespace)
        torch.manual_seed(117)
        attention = namespace['Attention'](192, 8, False).double()
        x = torch.randn(2, 11, 192, dtype=torch.float64, requires_grad=True)
        fast = attention(x)
        fast.square().mean().backward()
        fast_input_grad = x.grad.clone()
        fast_weight_grad = attention.qkv.weight.grad.clone()
        attention.zero_grad(set_to_none=True)
        x.grad = None
        namespace['USE_SDPA'] = False
        reference = attention(x)
        reference.square().mean().backward()
        torch.testing.assert_close(fast, reference, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(fast_input_grad, x.grad, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(fast_weight_grad, attention.qkv.weight.grad, atol=1e-10, rtol=1e-10)

    def test_sampler_covers_every_sample_and_transmits_current_epoch(self):
        sampler = EpochShuffleSampler(range(17), seed=117)
        sampler.set_epoch(3)
        first = list(sampler)
        self.assertEqual(first, list(sampler))
        self.assertEqual(sorted(index for epoch, index in first), list(range(17)))
        self.assertTrue(all(epoch == 3 for epoch, index in first))
        sampler.set_epoch(4)
        self.assertTrue(all(epoch == 4 for epoch, index in sampler))

    def test_dataset_pickles_and_augmentation_does_not_depend_on_worker_rng(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'train2017').mkdir()
            image = np.random.RandomState(117).randint(0, 255, (256, 192, 3), dtype=np.uint8)
            cv2.imwrite(str(root/'train2017/sample.jpg'), image)
            joints = [[40 + 5*(i % 5), 60 + 7*i, 2] for i in range(17)]
            annotation = dict(id=1, image_id=1, bbox=[20., 30., 130., 200.], keypoints=np.array(joints).ravel().tolist())
            dataset = SpawnPoseDataset(root, 'train2017', [annotation],
                {1:dict(file_name='sample.jpg', width=192, height=256)},
                dict(scale_factor=.35, rotation=45, sigma=2), [1], augment=True, seed=117)
            first = dataset[(3, 0)]
            np.random.seed(999)
            second = pickle.loads(pickle.dumps(dataset))[(3, 0)]
            for key in ['image', 'target', 'weight']:
                torch.testing.assert_close(first[key], second[key], atol=0, rtol=0)
            self.assertEqual(tuple(first['image'].shape), (3, 256, 192))
            self.assertEqual(tuple(first['target'].shape), (17, 64, 48))


if __name__ == '__main__':
    unittest.main()
