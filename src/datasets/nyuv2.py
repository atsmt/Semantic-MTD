"""NYUv2 (labelled subset) loader with deterministic sparse-seed protocols.

Expects the layout written by ``scripts/prepare_nyuv2.py``.

Seed protocols (sampled from GT depth with an RNG seeded by image name + protocol,
so every method sees exactly the same seeds):

    n<K>      K uniform random valid pixels           e.g. ``n500`` (standard NYUv2 DC)
    np<P>     P percent of valid pixels               e.g. ``np0.05`` (NP sweep, paper Fig. 4)
    mtd       paper App. C.1: density U(0.01 %, 0.1 %) of valid pixels, 10–20 % of
              them perturbed by a multiplicative factor U(0.7, 1.3) (our assumption:
              the paper does not specify the noise model)
"""

from __future__ import annotations

import glob
import os
import zlib
from typing import Optional, Tuple

import cv2
import numpy as np

# Eigen crop for NYUv2 evaluation (rows 45:471, cols 41:601 on 480x640)
EIGEN_CROP = (45, 471, 41, 601)


def sample_seeds(gt: np.ndarray, protocol: str, name: str,
                 region: Optional[np.ndarray] = None) -> np.ndarray:
    """Return a sparse depth map (0 = no seed) drawn from *gt* under *protocol*.

    *region* (bool mask) restricts where seeds may fall; NYUv2 uses the Eigen crop,
    since GT depth on the image border is unreliable and corrupts the fits.
    """
    rng = np.random.default_rng(zlib.crc32(f'{name}|{protocol}'.encode()))
    valid = gt > 0
    if region is not None:
        valid &= region
    ys, xs = np.nonzero(valid)
    n_valid = ys.size
    noisy_frac = 0.0
    if protocol.startswith('np'):
        k = int(round(n_valid * float(protocol[2:]) / 100.0))
    elif protocol.startswith('n') and protocol[1:].isdigit():
        k = int(protocol[1:])
    elif protocol == 'mtd':
        k = int(round(n_valid * rng.uniform(1e-4, 1e-3)))
        noisy_frac = rng.uniform(0.10, 0.20)
    else:
        raise ValueError(f'Unknown seed protocol {protocol!r} (n<K> | np<P> | mtd)')
    k = max(1, min(k, n_valid))
    pick = rng.choice(n_valid, size=k, replace=False)
    sparse = np.zeros_like(gt, dtype=np.float32)
    vals = gt[ys[pick], xs[pick]].astype(np.float32)
    if noisy_frac > 0:
        m = rng.random(k) < noisy_frac
        vals[m] *= rng.uniform(0.7, 1.3, size=int(m.sum())).astype(np.float32)
    sparse[ys[pick], xs[pick]] = vals
    return sparse


class NYUv2Dataset:
    """Iterate NYUv2 frames as ``(rgb, sparse, gt, name)`` like ``KITTIDCDataset``."""

    def __init__(
        self,
        root: str,
        split: str = 'test',
        protocol: str = 'n500',
        limit: Optional[int] = None,
        stride: int = 1,
        eigen_crop: bool = True,
    ):
        self.dir = os.path.join(root, split)
        files = sorted(glob.glob(os.path.join(self.dir, '*_rgb.png')))
        if not files:
            raise FileNotFoundError(
                f'No NYUv2 frames under {self.dir}. Run scripts/prepare_nyuv2.py first.'
            )
        self.names = [os.path.basename(f)[:-len('_rgb.png')] for f in files][::stride]
        if limit:
            self.names = self.names[:limit]
        self.protocol = protocol
        self.split = split
        self.eigen_crop = eigen_crop

    def __len__(self) -> int:
        return len(self.names)

    def _path(self, name, suffix):
        return os.path.join(self.dir, f'{name}_{suffix}.png')

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        name = self.names[idx]
        rgb = cv2.cvtColor(cv2.imread(self._path(name, 'rgb')), cv2.COLOR_BGR2RGB)
        gt = cv2.imread(self._path(name, 'depth'), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        sparse = sample_seeds(gt, self.protocol, f'{self.split}/{name}',
                              region=self.eval_mask(gt.shape) if self.eigen_crop else None)
        return rgb, sparse, gt, name

    def semantic(self, idx: int) -> np.ndarray:
        """Semantic class map (0 = unlabelled)."""
        return cv2.imread(self._path(self.names[idx], 'label'), cv2.IMREAD_UNCHANGED).astype(np.int64)

    def panoptic(self, idx: int) -> np.ndarray:
        """GT panoptic IDs ``class * 1000 + instance`` (0 = unlabelled); class = id // 1000."""
        lab = self.semantic(idx)
        inst = cv2.imread(self._path(self.names[idx], 'instance'), cv2.IMREAD_UNCHANGED).astype(np.int64)
        return np.where(lab > 0, lab * 1000 + inst, 0)

    def eval_mask(self, shape) -> np.ndarray:
        m = np.zeros(shape, dtype=bool)
        if self.eigen_crop:
            y0, y1, x0, x1 = EIGEN_CROP
            m[y0:y1, x0:x1] = True
        else:
            m[:] = True
        return m
