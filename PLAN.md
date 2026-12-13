# Semantic-MTD: plan

> **Status (2026-12-13):** all code is implemented and tested (17 unit tests). A first
> comparison on 10 NYUv2 test images is done: see
> `reports/2026-12-13_semantic_segmentation_results.md`. Full-set runs are next.

**Goal:** redo MTD's segment-wise recovery (paper §3.1) with segments from a semantic
model (Mask2Former) instead of superpixels, and measure under identical conditions
whether this improves metric depth.

## Background

MTD fits one affine map `ξ = a·d + b` (inverse depth `ξ = κ/z`) per segment from the
seeds inside it. Segments without enough seeds get `(a, b)` from neighbours over a k-NN
centroid graph, and a bilateral filter smooths the result. The segment set controls a
trade-off:

- **Segments too large:** one affine map can't absorb the depth model's local scale errors.
- **Segments too small:** too few seeds per segment, so fits are noisy and depend more on propagation.

A segment set must have contiguous IDs `0..N-1`, no unlabelled pixels, and connected
segments. `core.semantic.clean_label_map` enforces all three for every backend.

**Hypotheses:**
- **H1:** pure semantic segments help only at very sparse seeds. The 10-image test at
  500 seeds contradicts this.
- **H2:** semantic segments subdivided to a suitable size (Level 2) beat both.

## Methods (`src/configs/nyu_*.json`, all inheriting `nyu_base.json`)

| Config | Segment set | Role |
|---|---|---|
| `nyu_global` | One segment (global least squares) | Lower bound |
| `nyu_felzenszwalb` | Felzenszwalb superpixels | Original MTD baseline |
| `nyu_slic` | SLIC superpixels | Second superpixel baseline |
| `nyu_m2f_ade` | Mask2Former panoptic (ADE20K) | Level 1 |
| `nyu_hybrid_intersect` | Mask2Former ∩ Felzenszwalb | Level 2 |
| `nyu_hybrid_adaptive` | Mask2Former; segments > `max_area` or spanning > `max_depth_range` are split with SLIC | Level 2 |
| `nyu_oracle` | NYUv2 ground-truth instance labels | Reference |

Dropped on 2026-12-13: Mask2Former COCO (slightly worse than ADE) and the class-aware
propagation graph (no gain over adaptive split).

## Evaluation protocol

- **NYUv2:** labelled test split (654 images), Eigen crop, depth 0.1–10 m.
- **Seeds:** drawn from ground-truth depth inside the crop, with a deterministic RNG per image.
  - `n500`: 500 points (headline).
  - `mtd`: the paper's 0.01–0.1% with 10–20% noisy seeds. The noise model (×U(0.7, 1.3)) is our assumption.
  - `np0.01…np1.0`: density sweep.
- **Identical conditions:** cached Depth-Anything-V2-L relative depth and the same back end
  for every method. Only the segment set changes.
- **Metrics:** MAE, RMSE, AbsRel, δ₁ (plus SqRel, SILog, δ₂, δ₃). Paired Wilcoxon test against Felzenszwalb.
- Tune hyperparameters only on the NYUv2 train split, never on the test images.

## Next steps

| Step | Work | Status |
|---|---|---|
| 1 | Code, NYUv2 export, unit tests | ✅ |
| 2 | 10-image comparison of all methods | ✅ |
| 3 | Full 654-image test run: global, Felzenszwalb, Mask2Former ADE, adaptive split (~8 h CPU) | ⬜ |
| 4 | Tune Felzenszwalb and the adaptive-split thresholds on the train split | ⬜ |
| 5 | Seed-density sweep and `mtd` protocol; DADP on/off | ⬜ |
| 6 | KITTI DC with Mask2Former Cityscapes (outdoor) | ⬜ |
| 7 | Further datasets (VKITTI2/Hypersim with GT panoptic, ScanNet), UniDepth seeds for RGB-only input, other segmenters (OneFormer, SAM 2) | ⬜ |

**Open question:** GPU access. Mask2Former takes about 8 s per image on CPU, which is fine
for NYUv2 with caching but too slow for KITTI-scale sweeps.
