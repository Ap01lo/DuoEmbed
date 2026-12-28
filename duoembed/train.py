"""Single-device, two-stage DuoEmbed training. See TRAINING.md for the recipe."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import TrainingDataset
from .losses import AAMSoftmax, WEIGHTS, clean_targets, training_loss
from .model import DuoEmbed


def _seed(value):
    random.seed(value)
    np.random.seed(value % (2**32))
    torch.manual_seed(value)


def _digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def _lr(step, total, peak, floor, warmup):
    if step <= warmup:
        return peak * step / warmup
    fraction = (step - warmup) / (total - warmup)
    return floor + (peak - floor) * (1 + math.cos(math.pi * fraction)) / 2


def _optimizer(model, classifier, stage):
    if stage == 1:
        groups = [dict(params=[*model.parameters(), *classifier.parameters()], peak=3e-4, floor=1e-5)]
    else:
        base = [p for k, p in model.named_parameters() if not k.startswith('frame_act_head.')]
        groups = [dict(params=[*base, *classifier.parameters()], peak=2e-5, floor=5e-6),
                  dict(params=model.frame_act_head.parameters(), peak=1e-4, floor=1e-5)]
    return torch.optim.AdamW(groups, weight_decay=.01)


@torch.no_grad()
def _initialize(saved, model, classifier, dataset):
    cfg = saved['config']
    if (cfg['stage'] != 1 or cfg['mel_profile'] != model.mel_profile
            or cfg.get('ablation', 'full') != 'full' or 'aam_head' not in saved):
        raise ValueError('Stage 2 requires a full Stage 1 training checkpoint with matching frontend')
    n = len(saved['classes'])
    centers = dataset.initial_centers()
    if (dataset.class_names[:n] != saved['classes'] or n >= dataset.num_classes
            or set(centers) != set(range(n, dataset.num_classes))):
        raise ValueError('Expected the original Stage 1 speakers followed by meeting speakers with centers')
    model.load_state_dict(saved['model'])
    classifier.weight[:n].copy_(saved['aam_head']['weight'])
    for index, center in centers.items():
        classifier.weight[index].copy_(center)


def _forward(model, batch, device, bf16, classifier, stage):
    data = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    with torch.no_grad():
        target = clean_targets(model, data['clean'], data['classes'])
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        out = model(data['waveform'], reconstruct=True)
    _, terms, swap = training_loss(out, data['teacher'], data['frames'], target,
                                   data['classes'], data['overlap'], classifier, stage)
    return out, terms, swap, data


def _update(model, classifier, batch, optimizer, stage, device, bf16, microbatch):
    # Restore the *logical* batch denominators. A microbatch with no speaker
    # labels or no overlap must not change the weight of the other examples.
    size = len(batch['waveform'])
    valid = max(1, int((batch['classes'] >= 0).sum()))
    dual = max(1, int(batch['overlap'].sum()))
    values = torch.zeros(5, device=device)
    weights = values.new_tensor(WEIGHTS[stage])
    optimizer.zero_grad(set_to_none=True)
    for start in range(0, size, microbatch):
        part = {k: v[start:start + microbatch] for k, v in batch.items()}
        _, terms, _, _ = _forward(model, part, device, bf16, classifier, stage)
        v = int((part['classes'] >= 0).sum()) / valid
        n = len(part['waveform']) / size
        d = int(part['overlap'].sum()) / dual
        losses = torch.stack([terms['distill'] * v, terms['aam'] * v, terms['mel'] * n,
                              terms['act'] * n, terms['sep'] * d])
        (losses * weights).sum().backward()
        values += losses.detach()
    params = (p for group in optimizer.param_groups for p in group['params'])
    torch.nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True)
    optimizer.step()
    return values


@torch.inference_mode()
def _evaluate(model, loader, device, bf16, stage):
    model.eval()
    totals = torch.zeros(5, device=device, dtype=torch.float64)
    # Dev identities need not be in the training AAM vocabulary. AAM does
    # not influence PIT; use the same matching code without classification.
    def no_classifier(emb, labels):
        return emb.new_zeros(())

    for batch in loader:
        out, _, swap, data = _forward(model, batch, device, bf16, no_classifier, stage)
        def align(tensor):
            return torch.where(swap[:, None, None], tensor.flip(1), tensor)
        truth = align(data['frames']).bool()
        pred = out.frame_activity_logits >= 0
        dual = data['overlap'].bool() & (data['classes'] >= 0).all(1)
        cosine = F.cosine_similarity(out.embeddings, align(data['teacher']), dim=-1).amin(1)
        totals += torch.stack([(pred & truth).sum(), pred.sum(), truth.sum(), cosine[dual].sum(), dual.sum()])
    tp, predicted, true, similarity, count = totals.tolist()
    return {'activity_f1': 2 * tp / max(1, predicted + true),
            'weaker_double_teacher_cosine': similarity / count if count else None}


def _save(path, record):
    # A partial write must never replace a usable checkpoint.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as f:
        torch.save(record, f)
    os.replace(f.name, path)


def _emit(**event):
    print(json.dumps(event, allow_nan=False), flush=True)


def train(args):
    stage = args.stage
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    bf16 = not args.fp32 and device.type == 'cuda' and torch.cuda.is_bf16_supported()
    torch.set_num_threads(args.threads)
    _seed(args.seed)
    dataset = TrainingDataset(args.manifest, stage=stage, windows=args.windows, seed=args.seed)
    loader_args = dict(num_workers=args.workers, pin_memory=device.type == 'cuda')
    dev = None
    if args.dev_manifest:
        validation = TrainingDataset(args.dev_manifest, stage=1, windows=args.dev_windows, seed=args.seed + 31)
        validation.set_epoch(0)
        dev = DataLoader(validation, batch_size=args.microbatch, **loader_args)
    config = dict(stage=stage, mel_profile=args.mel_profile, epochs=args.epochs, windows=args.windows,
                  batch_size=args.batch_size, microbatch=args.microbatch, seed=args.seed,
                  precision='bf16' if bf16 else 'fp32', weights=list(WEIGHTS[stage]),
                  manifest_sha256=_digest(args.manifest), dev_windows=args.dev_windows,
                  dev_sha256=_digest(args.dev_manifest) if dev else None)
    args.output.mkdir(parents=True, exist_ok=True)
    last = args.output / 'last.pt'
    history_path = args.output / 'history.jsonl'
    if not args.resume and any((args.output / name).exists() for name in
                               ('last.pt', 'best.pt', 'history.jsonl', 'config.json')):
        raise ValueError('Existing run: resume from last.pt or choose another output directory')
    model = DuoEmbed(args.mel_profile)
    classifier = AAMSoftmax(dataset.num_classes)
    history = []
    if args.initialize or args.resume:
        saved = torch.load(args.initialize or args.resume, map_location='cpu', weights_only=True)
        if args.initialize:
            _initialize(saved, model, classifier, dataset)
            del saved
        else:
            if saved['config'] != config or saved['classes'] != dataset.class_names:
                raise ValueError('Resume requires the same training configuration, manifest and class order')
            model.load_state_dict(saved['model'])
            classifier.load_state_dict(saved['aam_head'])
            history = saved['history']
            if len(history) != saved['epoch']:
                raise ValueError('Incomplete checkpoint history')
    model.to(device)
    classifier.to(device)
    optimizer = _optimizer(model, classifier, stage)
    if args.resume:
        optimizer.load_state_dict(saved['optimizer'])
        del saved
    (args.output / 'config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    history_path.write_text(''.join(json.dumps(row) + '\n' for row in history), encoding='utf-8')
    updates = math.ceil(args.windows / args.batch_size)
    warmup = min(2, args.epochs) * updates if stage == 1 else 0
    best = max((row['score'] for row in history if row['score'] is not None), default=-math.inf)
    _emit(event='start', completed=len(history), device=str(device), config=config)
    for epoch in range(len(history) + 1, (args.stop_after or args.epochs) + 1):
        _seed(args.seed + epoch)
        dataset.set_epoch(epoch - 1)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(args.seed + epoch), **loader_args)
        model.train()
        running = torch.zeros(5, device=device)
        seen = 0
        start_time = time.monotonic()
        for step, batch in enumerate(loader, 1):
            for group in optimizer.param_groups:
                group['lr'] = _lr((epoch - 1) * updates + step, updates * args.epochs,
                                  group['peak'], group['floor'], warmup)
            size = len(batch['waveform'])
            running += size * _update(model, classifier, batch, optimizer, stage, device, bf16, args.microbatch)
            seen += size
            if step == 1 or step % args.log_every == 0 or step == updates:
                terms = (running / seen).tolist()
                metrics = dict(loss=sum(w * t for w, t in zip(WEIGHTS[stage], terms)),
                               terms=dict(zip(('distill', 'aam', 'mel', 'act', 'sep'), terms)),
                               lr=[g['lr'] for g in optimizer.param_groups])
                _emit(event='progress', epoch=epoch, step=step, windows=seen,
                      windows_per_second=seen / (time.monotonic() - start_time), **metrics)
        validation = _evaluate(model, dev, device, bf16, stage) if dev else {}
        score = validation.get('activity_f1' if stage == 1 else 'weaker_double_teacher_cosine')
        row = dict(epoch=epoch, windows=seen, dev=validation, score=score, **metrics)
        history.append(row)
        record = dict(config=config, model=model.state_dict(), classes=dataset.class_names,
                      aam_head=classifier.state_dict(), optimizer=optimizer.state_dict(),
                      epoch=epoch, history=history)
        if score is not None and score > best:
            best = score
            _save(args.output / 'best.pt', record)
        _save(last, record)
        with history_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, allow_nan=False) + '\n')
        _emit(event='epoch_complete', **row)
    return history


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', type=int, choices=(1, 2), required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--initialize', type=Path, help='Full Stage 1 training checkpoint for Stage 2')
    group.add_argument('--resume', type=Path, help='Continue the same run from OUTPUT/last.pt')
    parser.add_argument('--mel-profile', choices=('ears', 'canonical'), default='ears')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--fp32', action='store_true', help='Disable automatic CUDA BF16')
    parser.add_argument('--dev-manifest', type=Path, help='Held-out synthetic sources for selection')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--stop-after', type=int, help='Stop after this epoch without changing the schedule')
    for option, default in [('windows', 250000), ('batch-size', 128), ('microbatch', 16),
                            ('workers', 0), ('threads', 2), ('seed', 231137), ('log-every', 20),
                            ('dev-windows', 12000)]:
        parser.add_argument('--' + option, type=int, default=default)
    args = parser.parse_args(argv)
    if args.epochs is None:
        args.epochs = 48 if args.stage == 1 else 9
    if args.initialize and args.stage != 2:
        parser.error('--initialize is only for Stage 2')
    if args.stage == 2 and not (args.initialize or args.resume):
        parser.error('Stage 2 requires --initialize or --resume')
    if args.resume and args.resume.resolve() != (args.output / 'last.pt').resolve():
        parser.error('Resume from the same run directory using --resume OUTPUT/last.pt')
    if args.workers < 0 or args.seed < 0 or min(args.epochs, args.windows, args.batch_size,
                                                args.microbatch, args.threads, args.log_every, args.dev_windows) < 1:
        parser.error('Use nonnegative workers and seed, positive sizes and intervals')
    if args.stage == 2 and args.windows % 4:
        parser.error('Stage 2 requires --windows divisible by 4 for balanced Near/Far pairs')
    if args.stop_after is not None and not 1 <= args.stop_after <= args.epochs:
        parser.error('--stop-after must be within the planned epochs')
    return train(args)


if __name__ == '__main__':
    main()
