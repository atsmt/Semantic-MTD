# Semantic-MTD: progress update, 13 Dec 2026

**Summary.** I replaced MTD's superpixel segmentation step with a pluggable segmentation stage that can use Mask2Former semantic/panoptic segments. In a first comparison on 10 NYUv2 test images, the best new method (Mask2Former segments plus an adaptive split of oversized segments) has **33% lower MAE and 43% lower RMSE** than the original Felzenszwalb superpixels. It wins on all 10 images (p = 0.002). This is an early indication from a small sample, not a final result.

---

## 1. Background: what is being changed

MTD (Midas Touch for Metric Depth, CVPR 2026) converts the *relative* depth from Depth-Anything-V2 into *metric* depth using a few known depth points ("seeds"):

1. Depth-Anything-V2 (ViT-L) predicts relative depth for the image.
2. **The image is split into segments.** The original uses Felzenszwalb superpixels.
3. In each segment, a scale and shift (a, b) is fitted to the seeds by least squares, in inverse-depth space.
4. Segments with too few seeds inherit (a, b) from neighbouring segments through a k-nearest-neighbour graph.
5. An edge-aware bilateral filter smooths the result.

The project replaces step 2 with semantic segmentation (Mask2Former):
- **Level 1:** semantic segments replace the superpixels.
- **Level 2:** semantic segments are combined with superpixels.

The hypothesis is that object and surface boundaries are better places to change the depth fit than colour-based superpixel boundaries.

## 2. Experimental setup

| Setting | Value |
|---|---|
| Dataset | NYUv2 labelled test split (indoor, 654 images; **10 used here**: every 65th image, so they come from different scenes) |
| Seeds | 500 random ground-truth depth points per image, drawn inside the evaluation crop |
| Evaluation region | standard Eigen crop (rows 45–471, cols 41–601), depth range 0.1–10 m |
| Depth model | Depth-Anything-V2 ViT-L, input size 518 |
| Back end | MTD default: least-squares fit per segment, k = 4 graph propagation, bilateral filter; DADP off |
| Hardware | CPU only (no GPU) |

### Metrics

| Metric | Meaning | Better |
|---|---|---|
| **MAE** | mean absolute error, in metres | lower |
| **RMSE** | root mean squared error, in metres; penalises large errors more | lower |
| **AbsRel** | mean of \|pred − gt\| / gt: error relative to distance | lower |
| **δ₁** | fraction of pixels where max(pred/gt, gt/pred) < 1.25 | higher |
| Segments per image | average number of segments the method produces | n/a |
| Seeded segments | fraction of segments containing at least one seed | n/a |

## 3. Methods compared

| Method | Type | Description |
|---|---|---|
| Global fit | existing (lower bound) | One scale/shift for the whole image, with no segmentation. |
| **Felzenszwalb** | existing (**baseline**) | The original MTD segmentation: colour-based graph superpixels (scale 300, σ 0.5, min size 200). |
| SLIC | existing | Alternative superpixels: about 300 compact, regular superpixels. |
| Mask2Former ADE | new, Level 1 | Panoptic segments from Mask2Former Swin-L trained on ADE20K (150 indoor/outdoor classes). Small fragments under 200 px are merged into a neighbour. |
| Hybrid: intersection | new, Level 2 | Every Mask2Former segment is cut by the Felzenszwalb superpixel boundaries, giving the finest segmentation. |
| **Hybrid: adaptive split** | new, Level 2 | A Mask2Former segment is split with SLIC only when it is large (> 15 000 px) or covers a wide depth range (5–95 percentile spread > 0.15 of the normalised relative depth). Otherwise it is kept whole. |
| Ground-truth labels | reference | NYUv2's human-annotated object instances used directly as segments. |

## 4. Results (10 images, 500 seeds each)

| Method | Type | MAE (m) | RMSE (m) | AbsRel | δ₁ | Segments per image | Seeded segments |
|---|---|---|---|---|---|---|---|
| Global fit | existing | 0.164 | 0.307 | 0.055 | 0.970 | 1 | 100% |
| Felzenszwalb | existing (baseline) | 0.110 | 0.308 | 0.034 | 0.977 | 124 | 29% |
| SLIC | existing | 0.111 | 0.273 | 0.034 | 0.973 | 226 | 37% |
| Mask2Former ADE | new, Level 1 | 0.085 | 0.184 | 0.028 | 0.987 | 22 | 74% |
| Hybrid: intersection | new, Level 2 | 0.122 | 0.344 | 0.036 | 0.971 | 182 | 21% |
| **Hybrid: adaptive split** | new, Level 2 | **0.074** | **0.174** | **0.023** | **0.989** | 38 | 72% |
| Ground-truth labels | reference | 0.092 | 0.232 | 0.030 | 0.983 | 32 | 67% |

**Difference from the Felzenszwalb baseline** (paired Wilcoxon signed-rank test per image; negative Δ is better):

| Method | ΔMAE | p | ΔRMSE | p | ΔAbsRel | p |
|---|---|---|---|---|---|---|
| Global fit | +0.053 | 0.006 | −0.001 | 0.85 | +0.021 | 0.010 |
| SLIC | +0.001 | 0.43 | −0.034 | 0.63 | +0.000 | 0.56 |
| Mask2Former ADE | −0.025 | 0.19 | −0.124 | 0.08 | −0.005 | 0.32 |
| Hybrid: intersection | +0.011 | 0.06 | +0.036 | 0.002 | +0.003 | 0.19 |
| **Hybrid: adaptive split** | **−0.037** | **0.002** | −0.133 | 0.11 | **−0.011** | **0.004** |
| Ground-truth labels | −0.019 | 0.32 | −0.076 | 0.56 | −0.004 | 0.43 |

(With 10 images, p = 0.002 is the smallest p-value the test can give: the method was better on every image.)

## 5. Observations

1. **Fewer, larger segments work better at 500 seeds.** Felzenszwalb produces about 124 segments, and only 29% of them contain a seed. Most segments have to borrow parameters from neighbours, and the few-seed fits are unstable. This shows in Felzenszwalb's RMSE (0.308), which is no better than the global fit's: a few badly fitted segments produce large errors. Mask2Former's roughly 22 segments are 74% seeded.
2. **This contradicts the original hypothesis H1** ("semantic segments are too coarse; they only help when seeds are very sparse"). At 500 seeds, plain Mask2Former segments already beat superpixels on average, though not yet significantly.
3. **Adaptive splitting is the best of both.** It keeps semantic boundaries and splits only segments that are too big or too deep to be fitted by a single scale/shift, for example a long wall or floor receding into the distance.
4. **Intersecting with superpixels hurts.** It makes the segmentation finer (182 segments, 21% seeded), which makes the problem in (1) worse.
5. **Ground-truth labels are not an upper bound.** NYUv2 annotations are instance-level (individual books, chairs and so on), so they are too fragmented. Mask2Former's coarser "stuff" segments (wall, floor, ceiling) fit depth better.

## 6. Caveats

- **Only 10 images.** These differences show a direction; they are not definitive. The full 654-image evaluation is the next step.
- **No method has been tuned yet**, including the Felzenszwalb baseline. A Felzenszwalb setting with fewer, larger segments could narrow the gap. Tuning should be done on the train split.
- **One seed setting only** (500 points). The seed-density sweep (0.01–1%) and the paper's noisy-seed protocol are implemented but not yet run.
- **Speed:** Mask2Former takes about 8 s per image on CPU, against about 1 s for Felzenszwalb (a GPU would be much faster). The depth-fitting back end takes about 5 s per image for every method.
- **Not directly comparable with the paper's Table 2.** The paper uses about 1–1.5% seeds; here it is 500 points (about 0.2%).

### Bug found and fixed during evaluation

An earlier full-set baseline run (654 images) sampled seeds from the whole image, including the border that the Eigen crop excludes. NYUv2 depth there is unreliable, and those seeds distorted the fits: a global fit gave AbsRel 0.092 with border seeds and 0.057 with in-crop seeds. Seeds are now drawn only inside the crop. The numbers above use the fixed sampling. The earlier full-set numbers (global AbsRel 0.091, Felzenszwalb 0.039) are therefore pessimistic and will be re-run.

## 7. Code changes (uncommitted, on top of the v0.1 release)

### Modified existing files

| File | Change |
|---|---|
| `src/core/superpixels.py` | New entry point `compute_segments()` that dispatches to the old superpixels, Mask2Former, ground-truth label maps or the hybrid modes (intersection / adaptive split). Adds scikit-image SLIC. The original superpixel methods are unchanged. |
| `src/core/segment.py` | Guard so that the propagation graph handles a single segment (needed by the global-fit baseline). |
| `src/core/metrics.py` | Full metric set (MAE, RMSE, AbsRel, SqRel, SILog, δ₁–δ₃) with masks and aggregation helpers. |
| `src/run_kitti.py` | The pipeline accepts precomputed relative depth and segments, which enables caching. It uses `compute_segments()`. |
| `src/run_demo.py` | Uses the new segmentation entry point. Output is verified bit-identical to before. |
| `requirements.txt`, `README.md` | New dependencies (transformers, scipy, h5py, pytest) and usage documentation. |

### New files

| File | Purpose |
|---|---|
| `PLAN.md` | Implementation and experiment plan. |
| `src/core/semantic.py` | Mask2Former wrapper (Hugging Face) with on-disk caching, plus label-map cleanup: fill unlabelled pixels, split disconnected parts, merge small fragments, intersect two segmentations. |
| `src/datasets/nyuv2.py` | NYUv2 loader with deterministic seed sampling (fixed count, percentage, or the paper's noisy protocol), Eigen crop and ground-truth semantic/instance labels. |
| `src/run_eval.py` | Evaluation runner: per-image CSV, summary JSON, per-class errors, segment statistics and timing. Caches relative depth. |
| `src/configs/nyu_base.json`, `src/configs/nyu_*.json` | Shared settings in one base file; each method's config holds only its segmentation settings. |
| `src/utils/config.py` | Config loader with base-file inheritance. |
| `scripts/prepare_nyuv2.py` | Converts the official NYUv2 `.mat` file into per-image PNGs. |
| `scripts/run_matrix.py` | Runs the methods × seed-protocol grid. |
| `scripts/summarize_runs.py` | Results tables and paired significance tests. |
| `scripts/viz_segments.py`, `scripts/plot_segment_fits.py` | Visualisations of the segmentations and of the per-segment depth fits. |
| `tests/` | 17 unit tests (label-map utilities, metrics, graph, config loading). All pass. |
| `reports/` | This report. |

## 8. Proposed next steps

1. Run the full 654-image test set for the main methods (global, Felzenszwalb, Mask2Former ADE, adaptive split), about 8 h on CPU.
2. Tune Felzenszwalb and the adaptive-split thresholds on the NYUv2 train split, for a fair comparison.
3. Seed-density sweep (0.01–1%) to see where semantic segments help most.
4. Repeat on KITTI (Mask2Former Cityscapes) to test outdoor scenes.
