import argparse
from pathlib import Path
import wave

import numpy as np
import torch

from . import DuoEmbed, export_weights, load_model


@torch.inference_mode()
def infer(model, wav_path, output_path, batch_size=8):
    with wave.open(str(wav_path), 'rb') as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
            raise ValueError('Expected 16 kHz, mono, signed PCM16 WAV')
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2')
    if samples.size < 16000:
        raise ValueError('Expected at least one second of audio')
    windows = torch.from_numpy(samples.astype(np.float32) / 32768).unfold(0, 16000, 4000)
    device = next(model.parameters()).device
    embeddings, activity = [], []
    for batch in windows.split(batch_size):
        out = model(batch.to(device))
        embeddings.append(out.embeddings.cpu())
        activity.append(out.frame_activity_logits.sigmoid().cpu())
    with Path(output_path).open('xb') as stream:
        np.savez(stream, embeddings=torch.cat(embeddings).numpy(), activity=torch.cat(activity).numpy(),
                 start_samples=np.arange(len(windows), dtype=np.int64) * 4000)


def main():
    parser = argparse.ArgumentParser(prog='duoembed')
    sub = parser.add_subparsers(dest='command', required=True)
    check = sub.add_parser('check', help='Check a randomly initialized model')
    check.add_argument('--mel-profile', choices=['ears', 'canonical'], default='ears')
    export = sub.add_parser('export', help='Strip training-only parameters and metadata')
    export.add_argument('source')
    export.add_argument('destination')
    wav = sub.add_parser('infer', help='Extract complete 1 s windows from 16 kHz mono PCM16 WAV')
    wav.add_argument('weights')
    wav.add_argument('wav')
    wav.add_argument('output')
    wav.add_argument('--batch-size', type=int, default=8)
    for command in (check, wav):
        command.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    if args.command == 'export':
        export_weights(args.source, args.destination)
    elif args.command == 'infer':
        if args.batch_size < 1:
            parser.error('--batch-size must be positive')
        infer(load_model(args.weights, args.device), args.wav, args.output, args.batch_size)
    else:
        torch.manual_seed(0)
        model = DuoEmbed(args.mel_profile).to(args.device).eval()
        with torch.inference_mode():
            out = model(torch.randn(1, 16000, device=args.device))
        torch.testing.assert_close(out.embeddings.norm(dim=-1), torch.ones(1, 2, device=args.device))
        if out.frame_activity_logits.shape != (1, 2, 5) or not out.frame_activity_logits.isfinite().all():
            raise RuntimeError('Invalid activity output')
        print('Random model OK:', tuple(out.embeddings.shape), tuple(out.frame_activity_logits.shape))


if __name__ == '__main__':
    main()
