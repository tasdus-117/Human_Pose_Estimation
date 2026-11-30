"""Plot saved poses without loading models or scanning COCO."""
import ast
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def plotting_definitions(path):
    namespace = dict(np=np, plt=plt, VIS_THRESHOLD=.2)
    notebook = json.loads(path.read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        tree = ast.parse(''.join(cell['source']))
        tree.body = [node for node in tree.body if
                     isinstance(node, ast.FunctionDef) and node.name in
                     {'draw_pose', 'show_pose_comparison', 'review_panels',
                      'diagnostics', 'bbox_iou'} or
                     isinstance(node, ast.Assign) and any(
                         isinstance(target, ast.Name) and target.id == 'SKELETON'
                         for target in node.targets)]
        exec(compile(tree, str(path), 'exec'), namespace)
    return namespace


class PreviewBoxesTests(unittest.TestCase):
    def test_panels_draw_actual_gt_and_yolo_boxes_even_without_visible_joints(self):
        # Removing the rectangles or using GT boxes for both rows must fail.
        for path in sorted((ROOT/'notebooks').glob('*.ipynb')):
            with self.subTest(notebook=path.name), tempfile.TemporaryDirectory() as folder:
                ns = plotting_definitions(path)
                figures = []
                annotation = dict(id=1, image_id=7, bbox=[10, 15, 20, 30],
                                  keypoints=[0.] * 51, area=600)
                predictions = {'fixture': {'gt_bbox': [], 'yolo_bbox': []}}
                yolo = {7: [dict(bbox=[5, 8, 40, 50], score=.8)]}
                original = json.dumps([annotation, predictions, yolo])
                ns.update(RESULT_ROOT=Path(folder), REVIEW_IMAGE_IDS=[7],
                          MANIFESTS={'val2017': {'image_ids': [7]}},
                          INSTANCES={'val2017': [annotation]},
                          GT_BOXES={7: [dict(bbox=annotation['bbox'], score=1.)]},
                          FLIP_PAIRS=[], display=figures.append,
                          read_rgb=lambda *args: np.zeros((80, 100, 3), dtype=np.uint8),
                          save_json=lambda *args: None)
                with contextlib.redirect_stdout(io.StringIO()):
                    ns['review_panels'](predictions, yolo)
                axes = np.asarray(figures[0].axes).reshape(2, 3)
                for row, expected in [(0, (10, 15, 20, 30)), (1, (5, 8, 40, 50))]:
                    self.assertEqual(len(axes[row, 0].patches), 0)
                    self.assertEqual(len(axes[row, 1].patches), 1)
                    self.assertEqual(tuple(axes[row, 1].patches[0].get_bbox().bounds),
                                     (10, 15, 20, 30))
                    self.assertEqual(len(axes[row, 2].patches), 1)
                    self.assertEqual(tuple(axes[row, 2].patches[0].get_bbox().bounds), expected)
                self.assertTrue((Path(folder)/'comparison/pose_panel_7.png').is_file())
                self.assertEqual(json.dumps([annotation, predictions, yolo]), original)


if __name__ == '__main__':
    unittest.main()
