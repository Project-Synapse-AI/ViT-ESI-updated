# Is ViTESI lighter and faster than DeepSIF? (#44)

Written before measuring. Results go below.

## Question

ViTESI 6L has 3.57M parameters against 22.36M for the released DeepSIF. Fewer parameters do not guarantee less computation, less memory or less waiting time. This measures each one separately.

## Models

Frozen A4 ViTESI 6L (`532cbeee`), A4 ViTESI 3L (`aa050e47`) and DeepSIF exactly as released (`569c04fd`, code at `03ccfd7`). No pruning, quantisation, compilation or mixed precision for any of them.

## Measures

| Measure | How |
|---|---|
| Parameters, weight size | Counted from the loaded model, at 4 bytes each, next to the size of the checkpoint file |
| FLOPs | Two independent counts of matrix work for one 75 × 500 window, both covering all 500 time steps |
| Latency | Forward pass only. Input is already normalised, in memory and on the device |
| GPU memory | Peak allocated by PyTorch, with and without the weights |
| CPU memory | Largest growth of the process working set during the first forward pass |

**FLOPs.** The first count is a formula from the layer shapes: affine layers, both attention products, and all four LSTM gates in three layers. One multiply-add is two FLOPs. The second is PyTorch's `FlopCounterMode`, which records the operations that actually run. It does not see PyTorch's fused attention kernel or the fused LSTM kernels, so the count uses the unfused CPU paths. The two must agree within 1%. ViTESI must also equal the 4.955 GFLOPs already listed in #44. Biases, normalisation, activations, softmax and gate products are left out for every model. `count_flops.py`'s torchinfo route is not used, because it misses these fused parts.

**Latency.** RTX 3060 Laptop GPU and Ryzen 7 5800H, on mains power, FP32, `eval()` and `inference_mode()`, 8 CPU threads for every model. Batch 1, the single-patient case, and batch 16.

- Each model and device runs in its own fresh process, one at a time, for three rounds. The model order rotates between rounds so heating does not always hit the same one.
- Warm-up passes are thrown away: 30 on GPU and 5 on CPU for batch 1, 5 and 2 for batch 16.
- Timed passes per round: 100 on GPU and 30 on CPU for batch 1, 30 and 8 for batch 16.
- On GPU, `torch.cuda.synchronize()` runs before and after every timed pass.
- A run starts only when other programs use under 20% of the CPU and under 10% of the GPU.

**Fused attention.** PyTorch uses a fused encoder kernel for ViTESI by default in `eval()`, just as it uses fused LSTM kernels for DeepSIF. The main table keeps both defaults. ViTESI without the fused kernel is shown separately.

**Same outputs.** Inputs are the first 16 cases of `test2k_s1` at 5 dB. Before timing, each process compares the largest value at the EEG-peak frame with the scores stored by the GFP study, for every case. They must agree within 0.1%.

## How to read it, decided in advance

The number reported is the median over all timed passes, with the 5th to 95th percentile range and the median of each round. Ratios are DeepSIF divided by ViTESI.

- **Faster** or **slower** needs a median difference above 10%, in the same direction in all three rounds.
- Anything else is **about the same**.
- "Lightweight" is stated per measure. If ViTESI is smaller but not faster on some device, the report says so in the first lines.

**Limits known now:** one laptop, one PyTorch version, inference only. Laptop clocks vary with heat, so ratios are more reliable than absolute times. This says nothing about accuracy.
