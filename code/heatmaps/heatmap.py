# get from https://github.com/D2I-Group/awesome-vision-time-series/blob/main/src/time2img/heatmap.py

#!/usr/bin/env python
import numpy as np


def univariate_heatmap_array(
    x: np.ndarray,
    patch_size: int,
) -> np.ndarray:
    """Convert a 1D signal to a 2D heatmap array (patch_num, patch_size).

    Row i is samples x[i*patch_size:(i+1)*patch_size] -- a contiguous, phase-aligned
    chunk. Row i+1 is the same phase range one period later, so if patch_size equals
    a real periodicity of the signal, adjacent rows are phase-aligned repeats
    (row-to-row correlation == the signal's autocorrelation at lag patch_size).

    Args:
        x: 1D float array, length >= patch_size.
        patch_size: length of each contiguous chunk (row).

    Returns:
        float32 array of shape (patch_num, patch_size) where
        patch_num = len(x) // patch_size. No normalization is applied here.
    """
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    n = x.shape[0]
    patch_num = n // patch_size
    if patch_num < 1:
        raise ValueError(
            f"signal length {n} smaller than patch_size {patch_size}"
        )
    return x[: patch_num * patch_size].reshape(patch_num, patch_size).astype(np.float32, copy=False)