"""Rebuild the public Stage 2 example with FFmpeg + Flite, without corpus audio."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from duoembed import load_model


def say(voice, text):
    pcm = subprocess.check_output(['ffmpeg', '-loglevel', 'error', '-f', 'lavfi', '-i',
        f'flite=text={text}:voice={voice}', '-ar', '16000', '-ac', '1', '-f', 's16le', '-'])
    samples = np.frombuffer(pcm, dtype='<i2').astype('float32')
    return samples / max(abs(samples)) * .42


@torch.inference_mode()
def build(model):
    if model.stage != 2:
        raise ValueError('The published example uses Stage 2')
    def center(samples):
        y = model(torch.from_numpy(samples).unfold(0, 16000, 8000))
        slots = y.frame_activity_logits.amax(-1).argmax(-1)
        return torch.nn.functional.normalize(y.embeddings[torch.arange(len(slots)), slots].mean(0), dim=0)

    sources = np.zeros((2, 80000), 'float32')
    a = say('slt', 'We can start the meeting now and review our next experiment together')[:64000]
    b = say('rms', 'The second example shows how two different voices can overlap in a conversation')[:57600]
    sources[0, :len(a)] = a
    sources[1, 22400:22400+len(b)] = b
    refs = torch.stack([center(say('slt', 'Please put the green folder on the table next to my chair')),
                        center(say('rms', 'My train will arrive at the station before seven tomorrow morning'))])
    mix = sources.sum(0)
    out = model(torch.from_numpy(mix).unfold(0, 16000, 4000))
    rms = np.sqrt(np.mean(np.vstack([sources, mix]).reshape(3, 100, 800)**2, axis=-1))
    def quantize(x):
        return np.rint(np.asarray(x)*1000).astype(int).tolist()
    return dict(energy=quantize(rms), prob=quantize(out.frame_activity_logits.sigmoid()),
                cos=quantize(out.embeddings @ refs.T))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    trace = build(load_model(args.checkpoint))
    with args.output.open('x', encoding='utf-8') as f:
        f.write('const measuredTrace = ' + json.dumps(trace, separators=(',', ':')) + ';\n')
