# M3 · how each outcome will be read

Written on 24 December 2026, while the simulations were still running and **before any M3 focus was scored**. The margins and the claim rule are in [M3_DRAFT.md](M3_DRAFT.md#what-result-would-count-as-close-to-deepsif) and are not changed here. `m3_report.py` picks one paragraph below and fills in the numbers.

## Status of each margin

The plan says when a margin passes. It did not name the other two cases, so they are fixed here.

| Status | 95% interval for ViTESI minus DeepSIF |
|---|---|
| Met | Entirely on the allowed side of the margin |
| Outside | Entirely beyond the margin: worse than we allowed |
| Undecided | Contains the margin: the data cannot tell |

Only "met" on both measures supports "close to DeepSIF". "Outside" and "undecided" both mean no claim, but they say different things, so the report always names which one it is.

## Foci with no usable window

The committed plan says such a focus is **reported and left out**. It has no spike to score, so it enters neither the singles nor the pairs, and nothing is filled in for it. The report gives their count, share and IDs. Results therefore apply to foci where the simulation produced at least one clean, isolated spike. Dropping them does not depend on any model, because the choice uses the simulated source only.

This is different from a model that marks no regions on a valid input. That input stays in, as the plan says: it is counted, and its distance is the largest any model scored on that input set.

## Paragraphs

### Both margins met

{model} is close to the released DeepSIF on this test: over {n} new foci, its average precision differs by {ap} and its distance error by {le}, and both intervals stay inside the margins fixed before scoring. This means a similar overall ranking of regions and a similar distance, **not the same behaviour**: {recall}, {precision}, and it marks {regions}. {zero}

### One margin met

{model} is **not** shown to be close to DeepSIF, because that needs both margins. Over {n} new foci the {met} margin is met and the {other} margin is {other_status}. Average precision differs by {ap} and distance error by {le}. Report this as one of two margins met, and do not lead with the one that passed. Beside it: {recall}, {precision}, and it marks {regions}. {zero}

### Neither margin met

{model} is not close to DeepSIF on this test. Over {n} new foci neither margin is met: average precision is {ap_status} ({ap}) and distance error is {le_status} ({le}). Where a margin is outside, the loss is larger than the team agreed to accept. Beside it: {recall}, {precision}, and it marks {regions}. {zero}

### Inconclusive

This test does not settle whether {model} is close to DeepSIF. Over {n} new foci both intervals contain their margin: average precision differs by {ap} and distance error by {le}. This is neither evidence of closeness nor evidence of a real gap. No foci will be added to change the answer, because the model differences have now been seen. Beside it: {recall}, {precision}, and it marks {regions}. {zero}

## Second model

3L is read with the same paragraphs, after 6L. If 6L does not meet both margins, 3L gets this sentence whatever its own result is: *3L is reported for information only and supports no claim, because 6L had to pass first.*

## Limits that apply to every outcome

- Simulated spikes at one input setting (condition 0), with the same head model used to make and to solve the data. This is not evidence about patients.
- The claim covers single spikes on grown patches with 15 dB background, scored at the largest EEG peak. Pairs, 10-region patches, other backgrounds and single SNRs are descriptive, with no correction for the number of comparisons.
- The comparison is with the released DeepSIF weights, not with a DeepSIF trained on the same data as ViTESI.
