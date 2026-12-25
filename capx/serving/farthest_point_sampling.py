"""Farthest point sampling on the CPU, for the GraspNet server."""

from __future__ import annotations

import numpy as np
import torch


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """Indices ``[B, npoint]`` of the sampled points of ``xyz`` ``[B, N, 3]``.

    Picks the same points as pointnet2_utils' version. That one runs thousands of tiny
    GPU kernels in sequence, and each waits its turn when vLLM keeps the GPU busy:
    a GraspNet pass took 13 s instead of 0.4 s.
    """
    batch, count, _ = xyz.shape
    clouds = xyz.detach().cpu().numpy()
    farthest = torch.randint(0, count, (batch,)).tolist()
    picked = np.empty((batch, npoint), dtype=np.int64)
    for b, cloud in enumerate(clouds):
        x, y, z = np.ascontiguousarray(cloud.T)
        nearest = np.full(count, 1e10, dtype=cloud.dtype)
        index = farthest[b]
        for i in range(npoint):
            picked[b, i] = index
            squared = (x - x[index]) ** 2 + (y - y[index]) ** 2 + (z - z[index]) ** 2
            np.minimum(nearest, squared, out=nearest)
            index = int(nearest.argmax())
    return torch.from_numpy(picked).to(xyz.device)
