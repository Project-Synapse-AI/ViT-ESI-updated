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

## Results · 23 December 2026

Measured at `a483de8`, PyTorch 2.11.0+cu128. All 18 processes started on a quiet machine.

**Short answer.** On this laptop ViTESI 6L is smaller, needs less computation and is faster than the released DeepSIF on both GPU and CPU. The gain depends strongly on the setting, from 2.3 to 27 times. **One measure goes the other way:** on CPU with 16 windows at once, ViTESI needs more working memory.

### Size and computation, one 75 × 500 window

| | ViTESI 6L | ViTESI 3L | DeepSIF | DeepSIF / 6L |
|---|---:|---:|---:|---:|
| Parameters | 3.57M | 1.98M | 22.36M | 6.3× |
| Weights | 14.3 MB | 7.9 MB | 89.4 MB | 6.3× |
| Matrix FLOPs | 4.96 G | 2.61 G | 22.33 G | 4.5× |

Both FLOP counts agree exactly for every model, and 6L equals the 4.955 GFLOPs in #44. Checkpoint files are within 0.2% of the weight sizes.

### Latency, median ms per pass [5th to 95th percentile]

| | ViTESI 6L | ViTESI 3L | DeepSIF | DeepSIF / 6L, lowest to highest round |
|---|---:|---:|---:|---:|
| GPU, 1 window | 3.5 [2.8, 6.7] | 2.0 [1.6, 2.6] | 93.9 [93.3, 95.4] | **27×**, 22–30 |
| GPU, 16 windows | 25.9 [25.4, 26.9] | 13.4 [13.0, 13.7] | 126.7 [125.9, 127.4] | **4.9×**, 4.8–5.0 |
| CPU, 1 window | 35.5 [28.4, 58.3] | 18.7 [14.7, 35.8] | 331.7 [257.6, 419.8] | **9.3×**, 8.6–10.2 |
| CPU, 16 windows | 636 [505, 768] | 288 [260, 376] | 1490 [1364, 2704] | **2.3×**, 2.2–3.6 |

By the rule set in advance, both ViTESI depths are **faster** in all four settings, in all three rounds. 3L takes 45 to 57% of the 6L time.

### Memory

| | ViTESI 6L | ViTESI 3L | DeepSIF |
|---|---:|---:|---:|
| GPU peak with weights, 1 window | 30 MB | 24 MB | 200 MB |
| GPU peak with weights, 16 windows | 93 MB | 87 MB | 370 MB |
| CPU growth without weights, 1 window | 14 MB | 21 MB | 63 MB |
| CPU growth without weights, 16 windows | **193 MB** | **205 MB** | **128 MB** |

Adding the weights on CPU at 16 windows gives about 207 MB for 6L and 218 MB for DeepSIF, so the totals are close.

### ViTESI without the fused attention kernel

| | 6L default | 6L without | 3L default | 3L without |
|---|---:|---:|---:|---:|
| GPU, 1 window | 3.5 | 4.2 | 2.0 | 2.3 |
| GPU, 16 windows | 25.9 | 29.0 | 13.4 | 14.9 |
| CPU, 1 window | 35.5 | 25.2 | 18.7 | 13.3 |
| CPU, 16 windows | 636 | 452 | 288 | 253 |

The fused kernel helps on GPU and hurts on this CPU. ViTESI is faster than DeepSIF either way. The main table keeps the default.

### What this means

- The speed gap is much larger than the FLOP gap for one window on GPU. A likely reason is that an LSTM must work through its 500 time steps in order, while attention handles them together. This was not tested separately. With 16 windows the gap falls to about the FLOP ratio.
- Quote the setting with every speed-up. "27 times faster" is true only for one window on this GPU.
- Every model processes a 1-second window in under half a second at the median, even on CPU. For looking at single patient windows the difference is hardly noticeable. It matters for large batches, continuous use or weaker hardware.
- This does not show that ViTESI is as accurate. Being lighter is only useful next to the accuracy results in #42 and #44.

**Limits.** One laptop and one PyTorch version. CPU times drifted by up to 75% between rounds, with the last round slowest, so treat the absolute CPU times as rough. The direction held in every round. CPU memory was sampled about once per millisecond, and the 16-window figure excludes memory kept from the one-window passes. FLOPs cover matrix work only. DeepSIF is measured as released, so an optimised version could be faster.

**Checks.** Largest-value outputs matched the stored evaluation scores within 0.011% on all 16 cases in every process.

## Reproduce

About 8 minutes on an otherwise idle machine.

```powershell
& D:/dev/fyp/ViT-ESI-updated-fork/venv/Scripts/python.exe model_training/real_data/speed_benchmark.py run --data-root D:/dev/fyp/ViT-ESI-updated-fork --deepsif-root D:/dev/fyp/DeepSIF --gfp model_training/results/gfp-audit-20261223 --out model_training/results/speed-20261223
```
