import numpy as np
import torch

from core.metrics import calculate_depth_error
from core.segment import build_segment_graph


def test_metrics_values():
    gt = np.array([[1.0, 2.0], [4.0, 0.0]])
    pred = np.array([[1.0, 2.5], [2.0, 9.0]])
    e = calculate_depth_error(pred, gt, 1e-3, 10)
    assert e['n'] == 3
    assert np.isclose(e['mae'], (0 + 0.5 + 2) / 3)
    assert np.isclose(e['rmse'], np.sqrt((0 + 0.25 + 4) / 3))
    assert np.isclose(e['absrel'], (0 + 0.25 + 0.5) / 3)
    assert np.isclose(e['delta1'], 1 / 3)          # ratios 1, 1.25, 2: only the first is < 1.25


def test_metrics_mask():
    gt = np.ones((2, 2)); pred = np.ones((2, 2)); pred[0, 0] = 3
    m = np.ones((2, 2), bool); m[0, 0] = False
    assert calculate_depth_error(pred, gt, mask=m)['mae'] == 0


def test_graph_links_adjacent_segments():
    seg = torch.arange(4).repeat_interleave(10).repeat(10, 1)   # 4 vertical strips
    idx, _ = build_segment_graph(seg, torch.ones(4, dtype=torch.bool), k_neighbors=1)
    assert idx[1, 0].item() in (0, 2)      # nearest neighbour of strip 1 is adjacent


def test_single_segment_graph():
    idx, w = build_segment_graph(torch.zeros(5, 5, dtype=torch.long), torch.ones(1, dtype=torch.bool))
    assert idx.shape[0] == 1 and w.sum() == 0


def test_config_base_inheritance(tmp_path):
    import json
    from utils.config import load_config
    (tmp_path / 'base.json').write_text(json.dumps({'a': 1, 'alg': {'x': 1, 'seg': {'method': 'felzenszwalb'}}}))
    (tmp_path / 'child.json').write_text(json.dumps({'_base': 'base.json', 'alg': {'seg': {'method': 'global'}}}))
    assert load_config(str(tmp_path / 'child.json')) == {'a': 1, 'alg': {'x': 1, 'seg': {'method': 'global'}}}
