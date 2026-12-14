# 128- and 32-electrode head models (subsets of the 185)

Built by `build_185_subsets.py` from the 185 ccepcoreg files in `185/`. No new forward solution: the same fsaverage head,
BEM and 994-region source space as the 185.

**Which electrodes.** Farthest-point sampling on the 185 positions, starting at the top-most electrode (E81). Each next
pick is the electrode farthest from all picks so far. The first 128 picks form the 128 set and the first 32 the 32 set,
so 32 ⊂ 128 ⊂ 185. Every set covers the same scalp area as the 185; only the density changes. All channels exist in the
ccepcoreg recordings, so these models can also be run on the real data.

**Why not the standard GSN-HydroCel-128 / -32 layouts.** Their positions are not part of the 256 net, so they do not
exist in ccepcoreg. Taking the nearest 185 channel to each layout position leaves 10 of 32 and 33 of 128 positions
more than 15 mm off (up to 59 mm), because the 185 has no face or neck channels. That would mix a coverage change into
an electrode-count comparison.

**Leadfield.** Rows of the 185 file's `fwd_raw` (no reference) for the chosen electrodes, average-referenced over them.

| Set | Shape | Rank | Condition no. | Spacing (median) | Largest gap to an unused 185 electrode |
|---|---|---|---|---|---|
| 128 | 128 × 994 | 127 | 1990 | 20.0 mm | 19.0 mm |
| 32 | 32 × 994 | 31 | 56 | 40.2 mm | 34.6 mm |

(185 spacing median: 18.9 mm.)

**Files.** `N/electrodes_N.csv` and `N/checks_N.json` are committed. The `.mat` files are rebuilt, never committed:
`python data_generation/headmodels/build_185_subsets.py -check` writes them and stops if the channel list, the parent
185 file or the leadfield values differ from `checks_N.json`. The Kaggle job (`--electrodes 128` / `32`) runs this first.

**Data.** Same generator settings and seeds as the frozen sets. All samples of `train8k_s0`, `test2k_s1` and
`widepeak2k_s2` have the same simulated sources as the 75-electrode references (`fingerprint_dataset.py check
-sources_only`); only the EEG differs. EEG references: `data_generation/fingerprints/{128,32}/`.
