"""Label-map invariants required by MTD's segment-wise recovery."""

import cv2
import numpy as np
import pytest

from core.semantic import (
    VOID, clean_label_map, fill_void, intersect_label_maps, merge_small_segments,
    relabel_contiguous, split_connected_components,
)
from core.superpixels import compute_segments


def assert_valid_segment_set(seg, min_area=0):
    n = int(seg.max()) + 1
    assert seg.dtype == np.int32
    assert seg.min() == 0
    assert np.array_equal(np.unique(seg), np.arange(n)), 'labels must be contiguous 0..N-1'
    for lab in range(n):
        k, _ = cv2.connectedComponents((seg == lab).astype(np.uint8), connectivity=8)
        assert k - 1 == 1, f'segment {lab} is not connected'
    if min_area and n > 1:
        assert np.bincount(seg.ravel()).min() >= min_area


def toy_panoptic():
    """Two 'wall' pieces of the same id, a 'table', a tiny speck and void."""
    pan = np.full((60, 80), 1, np.int32)        # wall (id 1), split by a pillar
    pan[:, 35:45] = 2                           # pillar (id 2) separates the wall
    pan[40:55, 5:25] = 3                        # table
    pan[10:12, 60:62] = 4                       # 4-pixel speck
    pan[0:5, 0:80] = VOID                       # unlabelled band
    return pan


def test_relabel_contiguous():
    lab, old = relabel_contiguous(np.array([[5, 5], [9, 2]]))
    assert np.array_equal(lab, [[1, 1], [2, 0]]) and np.array_equal(old, [2, 5, 9])


def test_fill_void_assigns_every_pixel():
    pan = toy_panoptic()
    out = fill_void(pan)
    assert (out != VOID).all()
    assert out[0, 10] == 1 and out[0, 40] == 2   # nearest labels


def test_split_connected_components_splits_wall():
    pan = toy_panoptic()
    comp, parent = split_connected_components(fill_void(pan))
    assert list(parent).count(1) == 2            # wall left + wall right


def test_merge_small_segments_removes_specks():
    lab = np.zeros((20, 20), np.int32)
    lab[5:7, 5:7] = 1
    merged, keep = merge_small_segments(lab, min_area=10)
    assert merged.max() == 0 and list(keep) == [0]


def test_clean_label_map_invariants():
    seg = clean_label_map(toy_panoptic(), min_area=20)
    assert_valid_segment_set(seg, min_area=20)
    assert seg.max() + 1 == 4                     # wall ×2, pillar, table; speck merged away


def test_intersection_refines_both():
    a = np.zeros((10, 10), int); a[:, 5:] = 1
    b = np.zeros((10, 10), int); b[5:, :] = 1
    seg = clean_label_map(intersect_label_maps(a, b))
    assert seg.max() + 1 == 4


@pytest.fixture
def rgb():
    rng = np.random.default_rng(0)
    img = np.zeros((96, 128, 3), np.uint8)
    img[:, :64] = (200, 50, 50); img[:, 64:] = (40, 160, 60)
    img[30:70, 20:50] = (30, 30, 220)
    return np.clip(img + rng.integers(0, 10, img.shape), 0, 255).astype(np.uint8)


@pytest.mark.parametrize('cfg', [
    {'method': 'global'},
    {'method': 'felzenszwalb', 'felzenszwalb': {'scale': 100, 'sigma': 0.5, 'min_size': 50}},
    {'method': 'slic', 'slic': {'num_components': 40, 'compactness': 10}},
    {'method': 'felzenszwalb', 'force_connected': True},
])
def test_superpixel_backends_produce_valid_sets(rgb, cfg):
    seg = compute_segments(rgb, cfg)
    assert seg.shape == rgb.shape[:2]
    if cfg.get('force_connected') or cfg['method'] == 'global':
        assert_valid_segment_set(seg)
    else:
        assert np.array_equal(np.unique(seg), np.arange(seg.max() + 1))


def test_label_map_oracle(rgb):
    gt = np.zeros(rgb.shape[:2], np.int64)
    gt[:, :64] = 5 * 1000 + 1; gt[:, 64:] = 7 * 1000 + 1
    gt[0:3] = 0                                   # unlabelled
    seg = compute_segments(rgb, {'method': 'label_map'}, gt_labels=gt)
    assert_valid_segment_set(seg)
    assert seg.max() + 1 == 2


def test_semantic_hybrid_modes_with_stubbed_model(rgb, monkeypatch):
    import core.semantic as sem

    pan = np.ones(rgb.shape[:2], np.int32); pan[:, 64:] = 2
    monkeypatch.setattr(sem, 'predict_panoptic_cached', lambda img, c, key=None: pan)
    depth = np.tile(np.linspace(0, 1, rgb.shape[1]), (rgb.shape[0], 1))

    seg = compute_segments(rgb, {'method': 'mask2former', 'mask2former': {'min_area': 10}})
    assert_valid_segment_set(seg) ; assert seg.max() + 1 == 2

    cfg = {'method': 'semantic_hybrid', 'mask2former': {'min_area': 10},
           'semantic_hybrid': {'mode': 'intersect', 'min_area': 10,
                               'superpixel': {'method': 'slic', 'slic': {'num_components': 20}}}}
    seg = compute_segments(rgb, cfg)
    assert_valid_segment_set(seg, min_area=10) ; assert seg.max() + 1 > 2

    cfg['semantic_hybrid'] = {'mode': 'adaptive', 'min_area': 10, 'max_area': 2000, 'max_depth_range': 0.2}
    seg = compute_segments(rgb, cfg, depth_rel=depth)
    assert_valid_segment_set(seg, min_area=10) ; assert seg.max() + 1 >= 6
