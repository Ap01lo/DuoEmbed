# Training DuoEmbed

This single-device PyTorch recipe trains the full extractor and the AAM classifier. Stage 1 uses online synthetic mixtures. Stage 2 adapts the network using synthetic replay and paired meeting recordings. It implements the paper's schedule and losses, but does not include the original corpora, teacher, private feature caches, or trained weights. The public data adapter and your choice of splits, teacher features and augmentations can change the results. A successful smoke test does **not** reproduce the paper's scores.

## Run a small CPU check

From the repository root with the package installed (`python -m pip install -e .`), use new directories. The fixture contains generated signals and placeholder vectors, not real speakers. Even a one-step job uses the full network; reserve roughly 1.5 GB of temporary disk space for these examples.

```bash
python -m duoembed.prepare fixture data/smoke
python -m duoembed.train --manifest data/smoke/manifest.jsonl --stage 1 \
  --output outputs/smoke1 --device cpu --windows 4 --epochs 1 --batch-size 2 --microbatch 1
python -m duoembed.train --manifest data/smoke/manifest.jsonl --stage 2 \
  --output outputs/smoke2 --initialize outputs/smoke1/last.pt \
  --device cpu --windows 4 --epochs 1 --batch-size 2 --microbatch 1
python -m duoembed export outputs/smoke2/last.pt outputs/smoke2/inference.pt
python -m unittest discover -s tests -p test_train.py -v
```

## Prepare your data

Supply authorized data through the JSONL manifest accepted by `duoembed.data.TrainingDataset`. See `python -m duoembed.prepare --help` and the fixture for examples. Use 16 kHz mono PCM16 WAV, valid activity intervals, and real 192-D teacher vectors for research. Stage 1 needs at least two distinct source speakers. Stage 2 needs the same ordered source vocabulary and additional meeting entries. You can use the same combined manifest for both stages: Stage 1 trains on the synthetic sources only. Keep development and evaluation data out of the training manifest.

In the paper, frozen ERes2NetV2-Large teacher targets come from full isolated recordings before mixing. Clean Mel targets are computed from isolated audio aligned to the current second. For adaptation use a consistent meeting teacher center per participant from solo near-field speech. Paired near/far recordings are separate mono inputs sharing near-field targets, not stereo inputs. Use a held-out **synthetic-source** manifest for optional validation at either stage. The trainer cannot detect leakage between corpora.

## Full schedule

```bash
python -m duoembed.train --manifest data/train.jsonl --dev-manifest data/dev.jsonl \
  --stage 1 --output outputs/s1 --device cuda --workers 4
python -m duoembed.train --manifest data/train.jsonl --dev-manifest data/dev.jsonl \
  --stage 2 --output outputs/s2 --initialize outputs/s1/last.pt --device cuda --workers 4
```

| Setting | Stage 1 | Stage 2 |
| --- | --- | --- |
| Epochs | 48 | 9 |
| Windows per epoch | 250,000 | 125,000 synthetic + 62,500 near/far pairs |
| Logical batch / microbatch | 128 / 16 | 128 / 16 |
| AdamW weight decay / gradient norm limit | 0.01 / 5 | 0.01 / 5 |
| Learning rates | Warm up to 3e-4 in 2 epochs, cosine to 1e-5 | Activity head 1e-4 to 1e-5; other parameters and classifier 2e-5 to 5e-6, cosine, no warmup |
| KD, AAM, Mel, activity, separation weights | 1, 0.5, 0.5, 1, 0.1 | 1, 0.3, 0.3, 1.5, 0.1 |

The learning rate is updated per optimizer step, including a partial final batch. Short Stage 1 smoke runs cap warmup at the planned number of epochs. In Stage 2, `--windows` must be divisible by four. The 50:50 ratio holds across the epoch rather than each shuffled batch. Lower `--microbatch` to reduce activation memory: losses are normalized across the logical batch by windows (activity and Mel), valid sources (KD and AAM), or overlap windows (separation). Both stages use the same shared PIT matching cost; see [the loss API](MODEL.md#core-training-objective).

`--initialize` takes a **full Stage 1 training checkpoint** from this trainer. It copies the extractor and original AAM rows, initializes new speaker rows from meeting teacher centers, and starts a fresh Stage 2 optimizer. A stripped inference export cannot initialize or resume training. Use the same `--mel-profile` (`ears` by default, or `canonical`) across stages. The default is CUDA if available and otherwise CPU. CUDA uses BF16 autocast for the model forward pass if supported; `--fp32` disables it. CPU runs use FP32. Defaults: `--workers 0`, `--threads 2`, `--seed 231137`, `--log-every 20`, `--dev-windows 12000`.

## Logs, checkpoints and resume

Each run writes `config.json`, `history.jsonl` (one record per completed epoch), and an atomically replaced `last.pt`. JSON progress lines on stdout include unweighted mean component losses, weighted total loss, group learning rates and throughput. If validation is enabled, `best.pt` tracks highest activity F1 at Stage 1 and highest mean of the weaker matched teacher cosine on overlapping windows at Stage 2. Validation uses a fixed synthetic sample and the same PIT assignment, not closed-set identification or EER. If no valid dual window exists, the Stage 2 score is null and no best checkpoint is selected. Without validation only `last.pt` is saved.

Repeat the original command with `--resume OUTPUT/last.pt` instead of `--initialize` to continue from the last completed epoch. Use the original planned `--epochs`, not the number remaining. An interrupted partial epoch is repeated. To exercise resume without killing a process:

```bash
python -m duoembed.train --manifest data/smoke/manifest.jsonl --stage 1 --output outputs/resume \
  --epochs 3 --windows 4 --batch-size 2 --microbatch 1 --device cpu --stop-after 1
python -m duoembed.train --manifest data/smoke/manifest.jsonl --stage 1 --output outputs/resume \
  --epochs 3 --windows 4 --batch-size 2 --microbatch 1 --device cpu --resume outputs/resume/last.pt
```

Seeds for Python, NumPy, PyTorch, index-local sampling and loader shuffling are derived from the run seed and epoch. Resume checks configuration, manifest file digests and speaker order and restores model, classifier, optimizer and history. Keep referenced audio and targets unchanged: only manifest bytes are hashed. Bitwise equivalence across hardware, library versions or nondeterministic GPU kernels is not guaranteed.

**Keep training checkpoints private.** They contain speaker names, classifier weights, optimizer and other training state. Only load trusted files. For deployment use `python -m duoembed export outputs/s2/last.pt inference.pt`, then see [inference](MODEL.md#checkpoints-and-cli). Export is not permission to redistribute trained weights or voice data.
