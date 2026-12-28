---
license: mit
library_name: pytorch
tags:
- speaker-embeddings
- overlapping-speech
- speaker-verification
- audio
---
# DuoEmbed

One second of mono 16 kHz speech → two 192-D unit embeddings and two sets of five activity probabilities for the final 250 ms. No enrollment is needed for extraction. Slots are local, not persistent speaker IDs.

[Code and training](https://github.com/Ap01lo/DuoEmbed) · [Interactive demo](https://ap01lo.github.io/DuoEmbed/)

| File | Training | Intended use |
| --- | --- | --- |
| `duoembed-stage1-3dspeaker.safetensors` | Synthetic mixtures from 3D-Speaker | Base verification model |
| `duoembed-stage2-alimeeting.safetensors` | Stage 1 + AliMeeting adaptation with synthetic replay | Meeting embeddings |

These are inference-only exports, not resume checkpoints or Transformers models. Install from the GitHub repository, then run:

```bash
python -m pip install -e '.[hub]'
python tools/hub.py download --stage 2 --root weights
python -m duoembed infer weights/duoembed-stage2-alimeeting.safetensors sample.wav out.npz
```

Use mono PCM16 WAV, 16 kHz, at least one second. Outputs are collected every 250 ms. Continuous-overlap closed-set pair accuracy before/after adaptation: AliMeeting Near 68.42/72.49%, AISHELL-4 59.70/59.41%. Counts are given and same-meeting references may come from later speech. These are not online diarization results. Domains, short speech and interference can affect reliability. Only process authorized voices. Do not use these embeddings for consequential identity decisions. No datasets, labels or optimizer states are included.

## License

Both Stage 1 and Stage 2 inference weights are distributed under the [MIT License](LICENSE). Training data, teacher weights and the manuscript are not part of this grant.
