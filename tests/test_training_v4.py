"""Load notebook definitions without launching data scans or training jobs."""
import ast
import contextlib
import copy
import io
import json
import tempfile
import unittest
import hashlib
from pathlib import Path
from unittest import mock
import nbformat
import torch

ROOT = Path(__file__).resolve().parents[1]


def definitions():
    nb = nbformat.read(ROOT/'notebooks/Human_Pose_Estimation_Comparison_v4.ipynb', as_version=4)
    ns = {}
    tree = ast.parse(nb.cells[0].source)
    tree.body = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    exec(compile(tree, '<imports>', 'exec'), ns)
    with contextlib.redirect_stdout(io.StringIO()):
        exec(nb.cells[1].source, ns)
    for cell in nb.cells:
        tree = ast.parse(cell.source)
        tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        exec(compile(tree, '<v4 definitions>', 'exec'), ns)
    ns['DEVICE'] = torch.device('cpu')
    return ns


class EarlyStoppingTests(unittest.TestCase):
    def setUp(self):
        self.cls = definitions()['EarlyStopping']

    def test_patience_counts_validations_not_epochs(self):
        stop = self.cls(patience=2, min_delta=.001, min_epochs=0)
        self.assertFalse(stop.update(.5, 1))
        self.assertFalse(stop.update(None, 2))
        self.assertFalse(stop.update(.5002, 3))
        self.assertTrue(stop.update(.5003, 5))
        self.assertEqual(stop.bad_checks, 2)

    def test_significant_improvement_resets_counter(self):
        stop = self.cls(patience=2, min_delta=.001, min_epochs=0)
        for value, epoch in [(.5, 1), (.5001, 2), (.502, 3)]:
            self.assertFalse(stop.update(value, epoch))
        self.assertEqual(stop.bad_checks, 0)
        self.assertEqual(stop.best_score, .502)

    def test_minimum_epoch_and_disabled_policy(self):
        stop = self.cls(patience=2, min_delta=.001, min_epochs=4)
        for epoch in range(1, 5):
            self.assertFalse(stop.update(.5, epoch))
        self.assertTrue(stop.update(.5, 5))
        disabled = self.cls(enabled=False, patience=1)
        self.assertFalse(disabled.update(.5, 1))
        self.assertFalse(disabled.update(.4, 100))

    def test_resume_preserves_patience_and_rejects_changed_policy(self):
        stop = self.cls(patience=2, min_delta=.001, min_epochs=0)
        stop.update(.5, 1); stop.update(.5, 2)
        restored = self.cls(patience=2, min_delta=.001, min_epochs=0)
        restored.load_state_dict(stop.state_dict())
        self.assertTrue(restored.update(.5, 3))
        with self.assertRaises(ValueError):
            self.cls(patience=3).load_state_dict(stop.state_dict())

    def test_nonfinite_metric_rejected(self):
        with self.assertRaises(ValueError): self.cls().update(float('nan'), 1)


class FasterTrainingTests(unittest.TestCase):
    def test_decoded_cache_does_not_reread_or_mutate_same_image(self):
        ns = definitions()
        import cv2
        import numpy as np
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'image.jpg'
            cv2.imwrite(str(p), np.zeros((8, 8, 3), np.uint8))
            ns['decoded_rgb'].cache_clear()
            with mock.patch.object(cv2, 'imread', wraps=cv2.imread) as reader:
                first = ns['decoded_rgb'](str(p))
                second = ns['decoded_rgb'](str(p))
            self.assertEqual(reader.call_count, 1)
            self.assertIs(first, second)
            self.assertFalse(first.flags.writeable)


    def test_gradient_check_uses_one_host_scalar_and_catches_nonfinite(self):
        f = definitions()['finite_gradients']
        params = [torch.nn.Parameter(torch.ones(3)) for _ in range(3)]
        for p in params: p.grad = torch.ones_like(p)
        calls = []
        original = torch.Tensor.item
        def counted(tensor, *args):
            calls.append(1)
            return original(tensor, *args)
        with mock.patch.object(torch.Tensor, 'item', counted):
            self.assertTrue(f(params))
        self.assertEqual(len(calls), 1)
        params[1].grad[0] = float('inf'); self.assertFalse(f(params))
        params[1].grad[0] = float('nan'); self.assertFalse(f(params))

    def test_accumulation_tail_still_matches_combined_batch(self):
        ns = definitions()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = ns['accumulation_check']()
        self.assertTrue(result['equivalent'])
        self.assertEqual(result['group_samples'], [9, 2])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA AMP overflow check')
    def test_amp_overflow_does_not_advance_scheduler(self):
        ns = definitions(); ns['DEVICE'] = torch.device('cuda')
        name = 'simplebaseline_resnet50'
        model = torch.nn.Sequential(torch.nn.Linear(3, 68), torch.nn.Unflatten(1, (17, 2, 2))).cuda()
        next(model.parameters()).register_hook(lambda grad: torch.full_like(grad, float('inf')))
        before = next(model.parameters()).detach().clone()
        batch = dict(image=torch.ones(1, 3), target=torch.zeros(1, 17, 2, 2), weight=torch.ones(1, 17, 1))
        optimizer = torch.optim.SGD(model.parameters(), lr=.001)
        scheduler = ns['UpdateScheduler'](optimizer, ns['MODEL_CONFIG'][name], 1)
        scaler = torch.amp.GradScaler('cuda', enabled=True)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            _, steps, stats = ns['train_epoch'](name, model, [batch], optimizer, scheduler, scaler, 0, 0, accumulation=1)
        self.assertEqual(steps, 0)
        self.assertEqual(scheduler.step_count, 0)
        self.assertEqual(stats['amp_overflows'], 1)
        self.assertTrue(torch.equal(before, next(model.parameters())))

    def test_early_stop_saves_last_and_true_best_before_break(self):
        ns = definitions(); name = 'simplebaseline_resnet50'
        ns['MODEL_CONFIG'][name].update(epochs=8, accumulation=1)
        ns['EARLY_STOPPING'] = dict(enabled=True, patience=2, min_delta=.001, min_epochs=0)
        ns['MANIFEST_HASHES'] = {}; ns['RUN_ID'] = 'fixture'; ns['ENVIRONMENT'] = {'fixture': True}
        ns['identity'] = lambda n: dict(model=n, config=ns['MODEL_CONFIG'][n])
        ns['update_curves'] = lambda *args: None
        ns['loaders'] = lambda *args: ([None], [None])
        def build(*args, **kwargs):
            model = torch.nn.Linear(2, 1); model.initialization = {'fixture': True}
            return model
        ns['build_model'] = build
        def train(n, model, batches, optimizer, scheduler, scaler, epoch, step, **kwargs):
            scheduler.step()
            return .1, step+1, dict(samples=1, successful_updates=1, amp_overflows=0)
        ns['train_epoch'] = train
        ns['validate'] = lambda *args, **kwargs: (.1, [], [])
        ns['oks_nms'] = lambda records: records
        scores = iter([.5, .5002, .5003])
        ns['coco_metrics'] = lambda *args: dict(metrics={'AP': next(scores)})
        ns['MANIFESTS'] = {'val2017': {'image_ids': []}}
        with tempfile.TemporaryDirectory() as folder:
            ns['CHECKPOINT_ROOT'] = Path(folder)/'checkpoints'
            ns['RESULT_ROOT'] = Path(folder)/'results'
            with contextlib.redirect_stdout(io.StringIO()):
                summary = ns['train_model'](name)
            self.assertEqual(summary['reason'], 'early_stopping')
            self.assertEqual(summary['completed_epochs'], 3)
            last = torch.load(ns['CHECKPOINT_ROOT']/name/'last.pth', weights_only=False)
            best = torch.load(ns['CHECKPOINT_ROOT']/name/'best.pth', weights_only=False)
            self.assertTrue(last['early_stopping']['stopped'])
            self.assertEqual(last['early_stopping']['bad_checks'], 2)
            self.assertEqual(best['best_validation_AP'], .5003)
            ns['RESUME_PATHS'][name] = ns['CHECKPOINT_ROOT']/name/'last.pth'
            with contextlib.redirect_stdout(io.StringIO()):
                resumed = ns['train_model'](name)
            self.assertEqual(resumed['reason'], 'early_stopping')
            self.assertEqual(resumed['completed_epochs'], 3)


if __name__ == '__main__': unittest.main()
