# DuoEmbed model API

Python 3.10+, PyTorch 2.6+ and NumPy. The full network has 25,917,187 trainable parameters before calibration. A random initialization is only useful for testing the implementation.

## Extract embeddings

```python
import torch
from duoembed import load_model

model = load_model('inference.pt', device='cpu')  # eval mode
with torch.inference_mode():
    out = model(torch.randn(1, 16000))  # replace with a mono waveform
    activity = out.frame_activity_logits.sigmoid()
    slot = activity.amax(-1).argmax(-1)
    single = out.embeddings[torch.arange(len(slot)), slot]
```

`DuoEmbed.forward(waveform, reconstruct=False)` takes float32 audio `[B, 16000]`, one second per row at 16 kHz, conventionally scaled to `[-1, 1]`. It returns `Output`:

| Field | Shape | Meaning |
| --- | --- | --- |
| `embeddings` | `[B, 2, 192]` | Unit vectors pooled over the whole window |
| `frame_activity_logits` | `[B, 2, 5]` | Last 250 ms in five chronological 50 ms bins; apply sigmoid for probabilities |
| `mel_hat` | `[B, 2, 80, 100]` or `None` | Reconstructed source features only if requested and the auxiliary head is available |

The single-slot selection above assumes one speaker is present. Both slots always exist, including during silence. Their indices are local to each window. There is no speaker tracking, enrollment, clustering, or waveform synthesis. Pooling uses all 20 activity frames, detached, floored at probability 0.01 and repeated five times to match the 10 ms frame rate. Window normalization and pooling use the entire current second; the five activity outputs are not independent streaming predictions available before the window ends.

`DuoEmbed(mel_profile='ears', auxiliary=True)` initializes random weights. Both frontends left-pad 240 samples, use 400-sample Hann windows at 160-sample hops, and subtract each Mel bin's temporal mean. `ears` uses a 512-point FFT and 80 unnormalized triangular filters (20–7600 Hz, log floor `1e-7`). `canonical` uses a 400-point FFT and area-normalized filters (20–7800 Hz, floor `1e-6`). `model.forward_features(features, reconstruct=False)` bypasses both the frontend and mean subtraction; pass already normalized features `[B, 80, 100]` or `[B, 100, 80]`.

## Checkpoints and CLI

```sh
python -m duoembed check --mel-profile ears
python -m duoembed export original.pt inference.pt
python -m duoembed infer inference.pt input.wav output.npz --device cpu --batch-size 8
```

`load_model(path, device='cpu')` supports original full checkpoints with `config.stage`, `config.mel_profile` and `model` (state dict), or the inference export. For Stage 1/2, use `python -m duoembed export stage1.pt duoembed-stage1-3dspeaker.safetensors` for a non-pickle inference file, with `format=duoembed-v1`, `stage` and `mel_profile` in tensor-file metadata. Stage 3 uses a separate frozen activity head for pooling. Ablations and bare state dicts are not supported. Loading uses `torch.load(..., weights_only=True, map_location='cpu')` and strict state-dict checks; use trusted files only. `export_weights(source, destination)` serializes fresh inference tensors, stage, Mel profile and format tag; it omits auxiliary reconstruction, optimizer, training classifier, speaker labels and other training metadata. It does not quantize. Do not distribute the training checkpoint. Exporting does not change the license or privacy obligations of the trained model.

`infer` reads a mono PCM16 WAV at 16 kHz and processes complete windows only, starting at sample 0 with a hop of 4,000 samples. It rejects clips shorter than 1 s and ignores an incomplete tail. `np.load('output.npz', allow_pickle=False)` yields `start_samples` `[N]`, `embeddings` `[N, 2, 192]`, and `activity` probabilities `[N, 2, 5]`. For a start sample `s`, bin `j` spans `[s+12000+800*j, s+12000+800*(j+1))`. Neither `export` nor `infer` overwrites existing outputs. `check` and `infer` also accept `--device cuda` on supported machines.

## Core training objective

```python
from duoembed import DuoEmbed
from duoembed.losses import AAMSoftmax, clean_targets, training_loss

model = DuoEmbed().train()
classifier = AAMSoftmax(num_classes)
output = model(waveform, reconstruct=True)
clean_mel = clean_targets(model, clean, classes)
loss, terms, swap = training_loss(output, teacher, frames, clean_mel,
                                  classes, overlap, classifier, stage=1)
loss.backward()  # optimize both model.parameters() and classifier.parameters()
```

Provide all tensors and modules on the same device. Inputs follow reference source order: `clean` `[B, 2, 16000]` aligned isolated audio, `classes` int64 `[B, 2]` (negative for absent sources), `teacher` `[B, 2, 192]` fixed speaker targets, `frames` `[B, 2, 5]` binary activity labels for the final 250 ms and `overlap` bool `[B]` marking windows for the inter-slot penalty. Use finite placeholders for absent sources. `clean_targets` produces `[B, 2, 80, 100]` and zeros absent slots.

Matching compares identity and reversed source order under no gradient using cosine distance + 0.5 Mel L1 + 0.3 activity BCE. Ties keep the original order. `swap` is `[B]` and `terms` contains unweighted scalar losses in order: `distill`, `aam`, `mel`, `act`, `sep`. Stage 1 uses weights `(1, .5, .5, 1, .1)` and Stage 2 `(1, .3, .3, 1.5, .1)`. Distillation and AAM (margin 0.2 radians, scale 30) average over valid identities only. Separation averages `relu(cosine - .15)` over overlap windows only. Normalization is per supplied batch. For the two-stage trainer and dataset, see [Training](TRAINING.md) and [Data preparation](DATA.md).
