"""Checks before any 185-electrode ablation run: head model, and CNN/LSTM sizes matched to the 185-input ViTESI."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ablation.evaluate import build_model, load_leadfield_mat

HEAD = Path(__file__).resolve().parents[2] / "data_generation/headmodels/185"
VIT, CNN_WIDTH, LSTM_WIDTH = 3593698, 1873, 285


def count(name, **options):
    return sum(p.numel() for p in build_model(name, SimpleNamespace(**options), 185, 994, 500).parameters())


class Matched185(unittest.TestCase):
    def test_head_model(self):
        fwd = load_leadfield_mat(str(HEAD / "leadfield_185_20k.mat"))
        self.assertEqual(fwd.shape, (185, 994))
        self.assertTrue(np.isfinite(fwd).all())
        self.assertEqual(len(loadmat(HEAD / "electrode_185.mat")["eloc185"][0]), 185)

    def test_matched_sizes_are_closest(self):
        target = count("VIT", vit_embed_dim=256, vit_depth=6, vit_heads=8, vit_mlp_dim=512, vit_dropout=0.1)
        self.assertEqual(target, VIT)
        for name, key, width, extra in (("1DCNN", "inter_layer", CNN_WIDTH, {"kernel_size": 5}),
                                        ("LSTM", "lstm_hidden_size", LSTM_WIDTH, {})):
            low, chosen, high = (count(name, **{key: w}, **extra) for w in (width - 1, width, width + 1))
            self.assertLess(abs(chosen - target), min(abs(low - target), abs(high - target)), name)
            self.assertLess(abs(chosen / target - 1), 0.01, name)

    def test_forward_shape(self):
        for name, options in (("1DCNN", {"inter_layer": CNN_WIDTH, "kernel_size": 5}), ("LSTM", {"lstm_hidden_size": LSTM_WIDTH})):
            with torch.no_grad():
                y = build_model(name, SimpleNamespace(**options), 185, 994, 17)(torch.zeros(1, 185, 17))
            self.assertEqual(tuple(y.shape), (1, 994, 17))


if __name__ == "__main__":
    unittest.main()
