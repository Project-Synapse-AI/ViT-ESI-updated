# Smaller electrode sets from the original 75 (as in the DeepSIF electrode study)

Rong et al., "Deep learning-based EEG source imaging is robust under varying electrode configurations", Clin Neurophysiol 2025
([doi](https://doi.org/10.1016/j.clinph.2025.04.009), [PMC12629399](https://pmc.ncbi.nlm.nih.gov/articles/PMC12629399/)) tested DeepSIF
with 75, 64, 32, 21 and 16 electrodes. The smaller leadfields are rows of the 75-electrode leadfield, the simulated sources are the
same for every set, and one network is trained per set. This folder does the same with our broadband settings.

| Set | Electrodes | Source of the list |
|---|---|---|
| `sub64` | 64 | BioSemi 64 (layout of the 64-channel model in Sun et al., PNAS 2022) |
| `sub32` | 32 | BioSemi 32 |
| `sub21` | 21 | 10-20 system with Fpz and Oz |
| `sub16` | 16 | 10-20 system without the midline |

**To confirm:** the paper's own lists are in its Supplementary Fig. S1, which we have not compared with these.

**What differs from the paper**

| | Paper | Here |
|---|---|---|
| Sources | neural mass model spikes plus background activity | SEREEGA pulse x (1 + 1-300 Hz carrier), no background |
| Training samples | 310,128 | 8,000 (20 % validation) |
| Training SNR | 5, 10, 15 or 20 dB | uniform 5-15 dB |
| Window | 1 s | 0.5 s (500 samples at 1000 Hz) |
| Loss, learning rate | mean squared error, 3e-4 | cosine, 1e-3 (the team's DeepSIF settings) |

So compare the trend over electrode numbers with the paper, not the millimetres.

**Not the same as** `32map` / `128map` (`headmodel_netmap/`), which are EGI nets mapped onto the 256 net, or the team's `75sub` / `60sub`.

Notebooks: `../kaggle_netmap/{DeepSIF,ViTESI}_{sub64,sub32,sub21,sub16}_broadband_kaggle.ipynb`, built by `make_notebooks_netmap.py`.

**Status:** configuration check, sLORETA operator and a 12-sample generation pass locally for all four sets. No training yet.
