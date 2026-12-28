# Preparing local DuoEmbed training data

This adapter reads local, authorized recordings and **precomputed** teacher targets. It does not download a corpus, run a teacher, infer annotation boundaries, or distribute recordings. The generated smoke fixture contains only tones, synthetic noise and arbitrary random vectors. It tests plumbing, not speaker recognition.

## Five-minute check

From the project root after installation:

```sh
python -m duoembed.prepare fixture data/smoke
python -m duoembed.prepare validate data/smoke/manifest.jsonl --stage 2
python -m duoembed.prepare convert data/smoke/manifest.csv data/converted.jsonl --stage 2
```

Use a new or empty fixture directory. The command creates **both** a CSV example and a ready-to-use JSONL manifest. `convert` validates metadata and rewrites paths relative to the output's parent. It never overwrites an existing manifest, copies audio, resamples channels or computes embeddings. Use an ordinary local filesystem with hard-link support. `validate` checks file formats and lengths, teacher vectors, IDs and intervals, not speech content, separation quality or split leakage. Stage 1 accepts a source-only manifest. Stage 2 requires both sources and meeting pairs. Use the same manifest for both stages to preserve the stage-1 class prefix.

```python
from torch.utils.data import DataLoader
from duoembed.data import TrainingDataset

windows = TrainingDataset('data/smoke/manifest.jsonl', stage=2, windows=8, seed=42)
windows.set_epoch(0)
batch = next(iter(DataLoader(windows, batch_size=4)))
print({name: tuple(t.shape) for name, t in batch.items()})
```

## Input contract

UTF-8, one object per nonblank line. Standard JSON only; do not embed comments or extra fields. Relative file paths are resolved beside the manifest, **not** the shell's current directory. All WAVs are uncompressed mono 16 kHz signed PCM16. Times are integer **samples**, start inclusive, end exclusive. Teacher files are ordinary floating-point `.npy` arrays without pickle. Use trusted regular files that remain unchanged throughout training.

Example lines (filenames are illustrative; the smoke command generates its own files):

```jsonl
{"kind":"source","speaker":"p001","wav":"speech/001.wav","teacher":"teacher/001.npy","start":1600,"end":33600}
{"kind":"source","speaker":"p002","wav":"speech/002.wav","teacher":"teacher/002.npy"}
{"kind":"noise","wav":"aug/background.wav"}
{"kind":"rir","wav":"aug/room.wav"}
{"kind":"meeting","near":"meet/near_mix.wav","far":"meet/far.wav","start":8000,"sources":[{"speaker":"m01_A","wav":"meet/headset_A.wav","teacher":"teacher/m01_A.npy","activity":[[0,16000]]},{"speaker":"m01_B","wav":"meet/headset_B.wav","teacher":"teacher/m01_B.npy","activity":[[2400,4000],[12000,16000]]}]}
```

- **source**: one isolated speech-active segment of at least 16,000 samples. `start` defaults to 0, `end` to the WAV length. Trim or split long gaps using your own VAD before training: crops are treated as active throughout, and an all-zero crop raises an error. Provide at least two distinct speakers. Compute each teacher from the full corresponding isolated utterance before cropping or mixing, not from the mixture. A single `[192]` vector suffices.
- **meeting**: one synchronized, annotated one-second pair. `start` defaults to 0 and applies to **all** WAV files in this row. Use distinct near-field mixture and far-field files. `sources` lists one or two distinct speakers, each with an aligned near-field reference channel, a teacher target, and sorted, disjoint, nonempty activity intervals **relative to the start of the window** in `[0,16000)`. Intervals of different speakers may overlap. Near-field audio is read as supplied; pre-mask unwanted bleed if appropriate. Provide one row per desired training window (e.g., starts 0, 4000, 8000 …). Exclude meetings with missing supervision or segments with more than two participants speaking in that second.
- **teacher**: vectors `[192]` or `[N,192]`, finite and nonzero. Each vector is L2-normalized, then the mean is normalized. For meetings, use embeddings from that speaker's solo near-field training speech or one aggregated center. Reuse the same file per meeting speaker across rows. Different identities cannot share a teacher file. Scope IDs to avoid accidental collisions across unrelated meetings. Synthetic and meeting class namespaces are separate, even for the same string ID.
- **noise / rir**: optional noise WAVs (≥ 1 s) and room impulse responses (nonzero within the first second). Without them the adapter uses white noise and skips reverb. Do not use evaluation recordings for any training inputs, teacher centers or augmentation.

### CSV input

Columns are `kind,wav,speaker,teacher,start,end,near,far,sources`. Omit unused columns or leave individual cells empty. In particular, an isolated-speech bank only needs:

```csv
kind,wav,speaker,teacher
source,speech/001.wav,p001,teacher/001.npy
source,speech/002.wav,p002,teacher/002.npy
```

For meeting rows, `sources` contains the JSON array from above in a **single CSV field**. Use `csv.DictWriter` and `json.dumps(sources)` so quotes are escaped correctly. See the generated CSV for a working example. Relative input paths are resolved from the CSV directory.

## Sampling and labels

Stage 1 samples uniformly over distinct speaker IDs and then over recordings for each selected ID. Every request synthesizes a new deterministic crop for `(seed, epoch, index)`. Profile probabilities: 2% noise only, 8% silence, 30% solo, 30% full overlap, 10% second-speaker onset, 10% second-speaker offset, 10% turn switch. Onsets, offsets and switches use interior 50 ms boundaries. The sampler normalizes active crops to RMS 0.06 and attenuates the second source by a uniform 0–5 dB. Optional RIR convolution (50% if provided) aligns the peak to the origin, truncates to 1 s and preserves RMS. Additive noise (50% of speech windows) uses a uniform 5–25 dB SNR. Peak limiting rescales only the input mixture. These augmentation details are a portable public recipe, not a claim of bitwise reproduction of the original corpus pipeline.

Stage 2 uses groups of four indices: two online synthetic examples and one sampled meeting pair (near and far as **separate** inputs). The pair shares all targets. Sampling is without replacement if enough meeting windows exist, otherwise with replacement. Use `windows` divisible by four for an exact 50:50 split; an incomplete trailing group is truncated. Shuffle the dataset for optimization. Call `set_epoch` before iterating and recreate workers each epoch (no persistent workers). The class list is the sorted `source:` bank followed in stage 2 by sorted `meeting:` labels. `initial_centers()` returns the meeting labels' teacher centers keyed by class index.

| Item field | Shape | Meaning |
| --- | --- | --- |
| `waveform` | `[16000]` | Single input channel, float32 |
| `clean` | `[2,16000]` | Isolated or near-field references for Mel loss |
| `teacher` | `[2,192]` | Unit identity targets |
| `frames` | `[2,5]` | Float32 activity in final 250 ms; active if ≥400 of each 800 samples |
| `classes` | `[2]` | int64 labels, absent slots use −1 |
| `overlap` | `[]` | Boolean, any simultaneous activity in the full second |

Absent references, teacher targets and frames are zero-filled. Source order is consistent within an example; the loss chooses the slot permutation. See [MODEL.md](MODEL.md) for tensor use. Keep private files, manifests, outputs and classifier checkpoints outside public version control.
