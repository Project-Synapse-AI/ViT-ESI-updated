"""The vectorised gfp_scaling in model_training/utils/utl.py must equal the per-time-step loop it replaced (issue: gfp_scaling)."""
import numpy as np
import torch

from real_data_validation import paths

paths.ensure_model_training_on_path()
from utils.utl import gfp_scaling  # noqa: E402


def gfp_scaling_loop(M, j_pred, G):
    out = torch.zeros_like(j_pred)
    M_pred = G @ j_pred
    for t in range(j_pred.shape[1]):
        denom = 1 if torch.std(M_pred[:, t]) == 0 else torch.std(M_pred[:, t])
        out[:, t] = j_pred[:, t] * (torch.std(M[:, t]) / denom)
    return out


def test_equals_loop_version():
    g = torch.Generator().manual_seed(0)
    G = torch.randn(30, 80, generator=g, dtype=torch.float64)
    M = torch.randn(30, 40, generator=g, dtype=torch.float64)
    J = torch.randn(80, 40, generator=g, dtype=torch.float64)
    J[:, 5] = 0                                                           # zero prediction at one time step: denominator must fall back to 1
    assert torch.allclose(gfp_scaling(M, J, G), gfp_scaling_loop(M, J, G))
    assert np.isfinite(gfp_scaling(M, J, G).numpy()).all()
