<p align="center">
  <img src=".github/assets/duoembed.svg" width="104" alt="DuoEmbed dual-waveform logo">
</p>
<h1 align="center">DuoEmbed</h1>
<p align="center"><strong>Unified Speaker Embedding Extraction from Short-Duration<br>Single-Speaker and Overlapping Speech</strong></p>
<p align="center">
  <a href="https://ap01lo.github.io/DuoEmbed/"><img alt="Interactive demo" src=".github/assets/demo.svg"></a>
  <a href="https://huggingface.co/XulongZhao/DuoEmbed"><img alt="Hugging Face models" src=".github/assets/huggingface.svg"></a>
  <!-- Replace the pending badge with a linked arXiv badge after publication. -->
  <img alt="arXiv: coming soon" src=".github/assets/arxiv.svg">
  <a href="docs/assets/demo.mp4"><img alt="Watch the 24-second video" src=".github/assets/video.svg"></a>
</p>
<p align="center">
  <a href="#quick-start">Quick start</a> · <a href="TRAINING.md">Training</a> · <a href="DATA.md">Data</a> · <a href="MODEL.md">Model API</a> · <a href="EVALUATION.md">Evaluation</a> · <a href="LICENSE">MIT License</a>
</p>

DuoEmbed extracts two candidate **192-dimensional speaker embeddings** from **one second** of mono audio. Each slot also reports five activity probabilities for the final 250 ms. The same model handles solo and overlapping speech without enrollment or waveform reconstruction. Slot indices are local to each window.

[![Illustrated example with two active speakers](docs/assets/preview.png)](docs/assets/demo.mp4)

The four-scenario animation is schematic. The separate Stage 2 replay shows real offline predictions on synthetic speech. Open `docs/index.html` in a browser to switch among overlap, brief replies, rapid turns and solo speech. The page also reads exported model outputs locally. No external JavaScript, build tool, account or audio upload is required.

## Release scope

| Included | Not included |
| --- | --- |
| Full PyTorch architecture, two feature frontends, shared PIT and two-stage training | Pretrained checkpoints, teacher weights, datasets and speaker labels |
| WAV inference, inference-only export, scoring primitives and CPU tests | Private corpus files, raw teacher outputs and benchmark trial lists |
| Static project page, video, figures and offline inference example | End-to-end diarization or live browser inference |

This is a research implementation, not a one-command reproduction of the paper. The manuscript reports results for trained models; random initialization cannot reproduce those results.

## Quick start

Use Python 3.10+ in a fresh environment. Install an appropriate [PyTorch build](https://pytorch.org/get-started/locally/) first if you need a particular CPU or CUDA version.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -e .
python -m duoembed check
python -m unittest discover -s tests -v
```

Expected shape check with random weights: `Random model OK: (1, 2, 192) (1, 2, 5)`.

## Training and data preparation

[Training recipe](TRAINING.md) · [Data contract](DATA.md) · [Model card](hub/README.md)

Prepare a CSV or JSONL manifest of authorized mono files, activity intervals and **precomputed** teacher embeddings. The single-device trainer covers online mixing, Stage 1, paired near/far Stage 2 with synthetic replay, validation, checkpointing and resume. Corpus preparation, teacher acquisition and benchmark trial creation are separate from training. Test the whole path without a corpus:

```bash
python -m duoembed.prepare fixture data/smoke
python -m duoembed.prepare validate data/smoke/manifest.jsonl --stage 2
python -m duoembed.train --manifest data/smoke/manifest.jsonl --stage 1 --output outputs/s1-test --epochs 1 --windows 4 --batch-size 2 --microbatch 1 --device cpu
python -m duoembed.train --manifest data/smoke/manifest.jsonl --stage 2 --output outputs/s2-test --initialize outputs/s1-test/last.pt --epochs 1 --windows 4 --batch-size 2 --microbatch 1 --device cpu
```

The fixture uses generated signals and random targets; do not use those checkpoints to assess quality. For real training use new output directories and follow [the full schedule](TRAINING.md#full-schedule).

## Published checkpoints

Weights are distributed separately via [XulongZhao/DuoEmbed](https://huggingface.co/XulongZhao/DuoEmbed). Choose `--stage 1` for the base 3D-Speaker model or `--stage 2` for the AliMeeting-adapted model:

```bash
python -m pip install -e '.[hub]'
python tools/hub.py download --root weights --stage 2
python -m duoembed infer weights/duoembed-stage2-alimeeting.safetensors input.wav result.npz
```

The downloader checks the exact published bytes against [SHA256SUMS](hub/SHA256SUMS). The model loader is PyTorch, not Transformers. The weights are inference-only.

## Inference with your own compatible checkpoint

```bash
python -m duoembed export original.pt inference.pt
python -m duoembed infer inference.pt input.wav result.npz --device cpu
python tools/viewer_input.py result.npz local.json
```

Use a trusted checkpoint in the [documented format](MODEL.md), not an arbitrary speaker model. Input must be a mono 16 kHz PCM16 WAV of at least one second. Only complete windows are emitted at 250 ms hops. Select `local.json` under **Inspect your own model outputs** on the project page. Each bar chart shows signed embedding components, not an identity score. The five probabilities refer to the **last** 250 ms, not five equal divisions of the full window. The hop is not a measured end-to-end latency.

To integrate with another training stack, use `duoembed.losses.training_loss` with aligned source audio, labels and independent teacher targets. See [tensor shapes and training weights](MODEL.md#core-training-objective). For scoring use [evaluation notes](EVALUATION.md).

## Reported results

3D-Speaker verification EER (%), 1 s queries, variable-length enrollment. Pooled uses oracle alignment; Presence does not.

| System | Single | Pooled | Presence |
| --- | ---: | ---: | ---: |
| Direct Dual ASP | 6.65 | 12.05 | 14.79 |
| DuoEmbed Stage 1 | 5.98 | 9.60 | 11.66 |

On continuous overlap in real meetings, Stage 1 recovers the exact pair in 68.42% of AliMeeting Near windows and 59.70% of AISHELL-4 windows. These are within-meeting closed-set results, not diarization error rates. See [Evaluation](EVALUATION.md) for protocols and caveats.

## Privacy and responsible use

Treat voice recordings, embeddings and per-speaker labels as sensitive. Use authorized data, obtain appropriate consent and keep private outputs out of public repositories. This system is not validated for authentication, surveillance or consequential identity decisions. Dataset and weight permissions are separate from source-code permissions.

## Rebuild the offline replay

Run `python tools/make_trace.py weights/duoembed-stage2-alimeeting.safetensors new-trace.js` with FFmpeg built with `flite` support and the `slt` and `rms` voices. Review the output before replacing `docs/trace.js`. Different voice and resampling versions can change scores. The five-second mixture uses two synthetic English phrases. Reference centroids use separate phrases and the peak-activity rule, with a 0.5 s reference hop. The trace stores only 50 ms energy summaries, slot probabilities and cosine similarities, in thousandths. All 17 windows are shown in their original slot order. It is not a benchmark. No source recordings, raw voice vectors, or model weights are hosted on Pages.

## Project site

Publish `main` → `/docs` using GitHub Pages (Deploy from a branch). All code links point to [Ap01lo/DuoEmbed](https://github.com/Ap01lo/DuoEmbed), including in local previews. The site does not host a source archive.

## License

The DuoEmbed code and the two released inference checkpoints are licensed under the [MIT License](LICENSE). This grant does not cover the manuscript, third-party datasets, teacher weights or other third-party materials.
