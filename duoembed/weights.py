"""Strict full-model loading and inference-only export."""
from pathlib import Path

import torch

from .model import DuoEmbed


_FORMAT = 'duoembed-inference-v1'


def load_model(path, device='cpu'):
    """Load a trusted full training checkpoint or a DuoEmbed inference export."""
    if str(path).endswith('.safetensors'):
        from safetensors import safe_open
        with safe_open(str(path), framework='pt', device='cpu') as f:
            info = f.metadata() or {}
            if info.get('format') != 'duoembed-v1' or info.get('stage') not in ('1', '2'):
                raise ValueError('Expected a DuoEmbed Stage 1 or 2 inference export')
            model = DuoEmbed(info['mel_profile'], auxiliary=False)
            model.stage = int(info['stage'])
            model.load_state_dict({k: f.get_tensor(k) for k in f.keys()}, strict=True)
        return model.to(device).eval()
    saved = torch.load(path, map_location='cpu', weights_only=True)
    config = saved['config']
    if config.get('ablation', 'full') != 'full' or config['stage'] not in (1, 2, 3):
        raise ValueError('Expected a full model, stage 1, 2 or 3')
    if 'format' in saved and saved['format'] != _FORMAT:
        raise ValueError('Unknown inference format')
    model = DuoEmbed(config['mel_profile'], auxiliary='format' not in saved)
    model.stage = int(config['stage'])
    if model.stage == 3:
        model.freeze_for_activity_calibration()
    model.load_state_dict(saved['model'], strict=True)
    return model.to(device).eval()


def export_weights(source, destination):
    """Write a clean inference checkpoint without original metadata or optimizer storage."""
    model = load_model(source)
    model.aux_mel_head = None
    # Serialize fresh model tensors, never unfiltered objects from the training file.
    config = {'mel_profile': str(model.mel_profile), 'stage': model.stage}
    if str(destination).endswith('.safetensors'):
        if model.stage not in (1, 2):
            raise ValueError('Only stages 1 and 2 support this export')
        from safetensors.torch import save
        blob = save({k: v.contiguous() for k, v in model.state_dict().items()},
                    metadata={'stage': str(model.stage), 'mel_profile': model.mel_profile,
                              'format': 'duoembed-v1'})
        with Path(destination).open('xb') as stream:
            stream.write(blob)
        return
    with Path(destination).open('xb') as stream:
        torch.save({'format': _FORMAT, 'config': config, 'model': dict(model.state_dict())}, stream)
