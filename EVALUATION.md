# What the scores mean

These utilities consume unit vectors. They do not choose audio, run VAD, create enrollment splits, or load labels. They reproduce scoring operations, not the complete evaluation pipeline.

- **Single**: when the count is known to be one, select the slot with the largest activity probability over the five bins. Enrollment uses normalized within-recording means followed by a normalized mean across recordings for each speaker. Enrollment windows for dual-slot models hop by 0.5 s, not the meeting hop.
- **Strong, Weak, Pooled**: `align_to_clean(mixed, clean)` chooses one of two permutations by maximum summed cosine to the isolated query sources. Enrollment does not determine the permutation. Each output has one target and 239 nontargets, including the other speaker. Pool trials before computing EER. Do not average the two EERs.
- **Presence**: `presence(slots, enrollment)` compares `[N,2,D]` to `[K,D]` without alignment. Each of the 3,384 mixed queries has two targets and 238 nontargets. `eer_percent(targets, scores)` interpolates FAR and FRR across score thresholds, returning a percentage.
- **Meetings**: `pair_hits(slots, centers, reference)` uses per-query speaker centers `[N,K,D]` and reference column indices `[N,2]`. Each slot selects its closest identity independently. A duplicate prediction fails. Pool boolean hits over windows. Centers use labeled solo windows excluding any that intersect the query, and may use future speech. Compute separately per meeting before concatenating hits. Counts are known. Continuous overlap is a subset of the windows with the same pair throughout the final 250 ms.
- **Visualization**: the four Stage 2 t-SNE examples have a separate activity-based selection and oracle coloring rule. They cannot be scored as predictions.

```python
import numpy as np
from duoembed.scoring import align_to_clean, presence, eer_percent, pair_hits

centers = np.eye(3)
slots = centers[[[1, 0]]]
clean = centers[[[0, 1]]]
assert np.array_equal(align_to_clean(slots, clean), clean)
assert pair_hits(slots, centers[None], [[0, 1]]).all()
assert eer_percent([[1, 1, 0]], presence(slots, centers)) == 0
```
