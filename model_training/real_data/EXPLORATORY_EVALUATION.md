# Exploratory P2/P3 evaluation protocol

Use the six windows pinned by [#22](https://github.com/Project-Synapse-AI/ViT-ESI-updated/issues/22). Keep each 500-sample window separate and use the released column order. Transpose `data` to channel-first and divide each window by its maximum absolute value. This follows the inherited ViTESI real-data input scaling. Use those normalized samples for every method. An average-reference projection inside the sLORETA inverse applies to both EEG and lead field as specified in #23. Apply no additional filtering, padding, resampling, rereferencing of learned-model inputs or output GFP scaling.

Choose the region with the largest RMS output over all 500 samples. Ties go to the smallest zero-based region ID. Compute the Euclidean distance from that region's patient-surface centroid to the equally weighted mean of that patient's resection-region centroids. Record resection membership and the within-patient mean distance and membership count. The Curry surfaces use the millimetre scale documented by #22.

The exploratory protocol uses the assumed native montage from the frozen manifest. The Table 5.6 replay remains unverified pending the original historical inputs and scoring artifacts.
